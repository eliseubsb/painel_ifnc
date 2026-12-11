import os
import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
import plotly.graph_objects as go
import yfinance as yf

st.set_page_config(page_title="Terminal Gamma IFNC", page_icon="⚡", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
    .stApp { background-color: #0B0E14; color: #E2E8F0; }
    div[data-testid="stMetric"] {
        background-color: #131722;
        border: 1px solid #2A2E39;
        padding: 12px 14px;
        border-radius: 8px;
    }
    div[data-testid="stMetricLabel"] { color: #94A3B8 !important; font-size: 0.82rem !important; }
    div[data-testid="stMetricValue"] { color: #F8FAFC !important; font-size: 1.35rem !important; font-weight: 700 !important; }
</style>
""", unsafe_allow_html=True)

ATIVOS_CONFIG = {
    "ITUB4": {"yf": "ITUB4.SA", "spot_fb": 34.50, "peso": 0.24, "iv_base": 0.26},
    "B3SA3": {"yf": "B3SA3.SA", "spot_fb": 12.80, "peso": 0.16, "iv_base": 0.34},
    "BBDC4": {"yf": "BBDC4.SA", "spot_fb": 15.20, "peso": 0.15, "iv_base": 0.31},
    "BPAC11": {"yf": "BPAC11.SA", "spot_fb": 36.00, "peso": 0.14, "iv_base": 0.33},
    "BBAS3": {"yf": "BBAS3.SA", "spot_fb": 28.40, "peso": 0.13, "iv_base": 0.25},
    "BBSE3": {"yf": "BBSE3.SA", "spot_fb": 35.10, "peso": 0.08, "iv_base": 0.22},
}

def preco_bs(S, K, T, r, sigma, tipo):
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if tipo == "Call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

def calcular_iv_e_gregas(premio, S, K, T, r, tipo, iv_fallback):
    T = max(T, 1e-4)
    try:
        iv = brentq(lambda x: preco_bs(S, K, T, r, x, tipo) - premio, 0.05, 2.5, maxiter=40)
    except Exception:
        iv = iv_fallback
    d1 = (np.log(S / K) + (r + 0.5 * iv ** 2) * T) / (iv * np.sqrt(T))
    gamma = norm.pdf(d1) / (S * iv * np.sqrt(T))
    delta = norm.cdf(d1) if tipo == "Call" else norm.cdf(d1) - 1.0
    return iv, delta, gamma

@st.cache_data(ttl=300)
def buscar_cotacoes_ao_vivo():
    spots = {}
    for ticker, cfg in ATIVOS_CONFIG.items():
        try:
            hist = yf.Ticker(cfg["yf"]).history(period="1d")
            spots[ticker] = float(hist["Close"].iloc[-1]) if not hist.empty else cfg["spot_fb"]
        except Exception:
            spots[ticker] = cfg["spot_fb"]
    ifnc_pts = 14500.0
    for simb in ("^IFNC.SA", "IFNC11.SA"):
        try:
            hist_idx = yf.Ticker(simb).history(period="1d")
            if not hist_idx.empty and float(hist_idx["Close"].iloc[-1]) > 1000:
                ifnc_pts = float(hist_idx["Close"].iloc[-1])
                break
        except Exception:
            pass
    return spots, ifnc_pts

def carregar_dados(taxa_selic, choque_spot_pct):
    spots_live, ifnc_base = buscar_cotacoes_ao_vivo()
    ifnc_atual = ifnc_base * (1 + choque_spot_pct / 100.0)
    if os.path.exists("cadeia_ifnc_b3.parquet"):
        df_b3 = pd.read_parquet("cadeia_ifnc_b3.parquet")
        data_ref = df_b3["Data_Ref"].iloc[0] if "Data_Ref" in df_b3.columns else "B3"
        hoje = pd.Timestamp.today().normalize()
        registros = list()
        for _, row in df_b3.iterrows():
            ativo = row["Ativo"]
            if ativo not in spots_live:
                continue
            spot_atual = spots_live[ativo] * (1 + choque_spot_pct / 100.0)
            dte = max(int(np.busday_count(hoje.date(), pd.to_datetime(row["Vencimento"]).date())), 1)
            T = dte / 252.0
            horizonte = "Day Trade (0-5 DTE)" if dte <= 5 else ("Swing Trade (6-25 DTE)" if dte <= 25 else "Estruturacao (>25 DTE)")
            strike = float(row["Strike"])
            dist_pct = ((strike / spot_atual) - 1) * 100
            if abs(dist_pct) > 10:
                continue
            faixa = round(dist_pct * 2) / 2
            pontos_ifnc = round(ifnc_atual * (1 + faixa / 100.0))
            iv, delta, gamma = calcular_iv_e_gregas(float(row["Premio_Fech"]), float(row["Spot_Fech"]), strike, T, taxa_selic, row["Tipo"], ATIVOS_CONFIG[ativo]["iv_base"])
            oi = int(row["OI_Abs"])
            sinal = 1 if row["Tipo"] == "Call" else -1
            registros.append({"Ativo": ativo, "Spot": spot_atual, "Tipo": row["Tipo"], "DTE": dte, "Horizonte": horizonte, "Strike": strike, "Faixa_Spot_%": faixa, "Pontos_IFNC": pontos_ifnc, "OI_Abs": oi, "IV_%": iv * 100, "Delta": delta, "DEX_M": (oi * delta * spot_atual) / 1e6, "GEX_M": (sinal * oi * gamma * (spot_atual ** 2) * 0.01) / 1e6})
        if registros:
            return pd.DataFrame(registros), ifnc_atual, f"B3 Oficial ({data_ref}) + Live"

    np.random.seed(42)
    registros = list()
    for ativo, cfg in ATIVOS_CONFIG.items():
        spot_atual = spots_live[ativo] * (1 + choque_spot_pct / 100.0)
        for dte in (2, 5, 12, 21, 42, 63):
            T = dte / 252.0
            horizonte = "Day Trade (0-5 DTE)" if dte <= 5 else ("Swing Trade (6-25 DTE)" if dte <= 25 else "Estruturacao (>25 DTE)")
            for m in np.arange(-0.08, 0.085, 0.005):
                strike = round(spots_live[ativo] * (1 + m), 2)
                faixa = round((((strike / spot_atual) - 1) * 100) * 2) / 2
                pontos_ifnc = round(ifnc_atual * (1 + faixa / 100.0))
                iv = np.clip(cfg["iv_base"] - 0.35 * m + 0.8 * (m ** 2), 0.12, 0.80)
                liq = np.exp(-18 * (m ** 2)) * (100000 / spot_atual) * cfg["peso"] * 5
                for tipo, mult in (("Call", 1.2 if m >= 0 else 0.6), ("Put", 1.3 if m <= 0 else 0.5)):
                    oi = int(np.random.poisson(liq * mult))
                    if oi == 0:
                        continue
                    d1 = (np.log(spot_atual / strike) + (taxa_selic + 0.5 * iv ** 2) * T) / (iv * np.sqrt(T))
                    gamma = norm.pdf(d1) / (spot_atual * iv * np.sqrt(T))
                    delta = norm.cdf(d1) if tipo == "Call" else norm.cdf(d1) - 1.0
                    sinal = 1 if tipo == "Call" else -1
                    registros.append({"Ativo": ativo, "Spot": spot_atual, "Tipo": tipo, "DTE": dte, "Horizonte": horizonte, "Strike": strike, "Faixa_Spot_%": faixa, "Pontos_IFNC": pontos_ifnc, "OI_Abs": oi, "IV_%": iv * 100, "Delta": delta, "DEX_M": (oi * delta * spot_atual) / 1e6, "GEX_M": (sinal * oi * gamma * (spot_atual ** 2) * 0.01) / 1e6})
    return pd.DataFrame(registros), ifnc_atual, "Sintetico + Cotacoes Live"

def calcular_max_pain(df_sub):
    niveis = sorted(df_sub["Pontos_IFNC"].unique())
    if not niveis:
        return 0
    calls = df_sub[df_sub["Tipo"] == "Call"]
    puts = df_sub[df_sub["Tipo"] == "Put"]
    melhor_nivel, menor_dor = niveis[0], float("inf")
    for p in niveis:
        dor_call = ((p - calls["Pontos_IFNC"]).clip(lower=0) * calls["OI_Abs"]).sum()
        dor_put = ((puts["Pontos_IFNC"] - p).clip(lower=0) * puts["OI_Abs"]).sum()
        if dor_call + dor_put < menor_dor:
            menor_dor = dor_call + dor_put
            melhor_nivel = p
    return int(melhor_nivel)
st.sidebar.header("⚡ Terminal IFNC")
horizontes = st.sidebar.multiselect("Vencimento (DTE):", ("Day Trade (0-5 DTE)", "Swing Trade (6-25 DTE)", "Estruturacao (>25 DTE)"), default=("Day Trade (0-5 DTE)", "Swing Trade (6-25 DTE)"))
ativos = st.sidebar.multiselect("Cesta IFNC:", list(ATIVOS_CONFIG.keys()), default=list(ATIVOS_CONFIG.keys()))
ifnc_manual = st.sidebar.number_input("Pontos IFNC Atual (0 = auto):", min_value=0, max_value=50000, value=0, step=50)
choque = st.sidebar.slider("Simular Variacao (%):", -5.0, 5.0, 0.0, 0.25)
selic = st.sidebar.slider("Selic (% a.a.):", 8.0, 16.0, 12.25, 0.25) / 100.0
if st.sidebar.button("Atualizar Agora"):
    st.cache_data.clear()

df_raw, ifnc_auto, status_fonte = carregar_dados(selic, choque)
ifnc_ref = float(ifnc_manual) if ifnc_manual > 0 else ifnc_auto
df_raw["Pontos_IFNC"] = (ifnc_ref * (1 + df_raw["Faixa_Spot_%"] / 100.0)).round(0).astype(int)
df = df_raw[(df_raw["Horizonte"].isin(horizontes)) & (df_raw["Ativo"].isin(ativos)) & (df_raw["Faixa_Spot_%"].between(-8.0, 8.0))]

st.markdown(f"### ⚡ Terminal Gamma — IFNC Sintetico ({int(ifnc_ref):,} pts)".replace(",", "."))
st.caption(f"Fonte: {status_fonte} | Peso: ITUB4, B3SA3, BBDC4, BPAC11, BBAS3, BBSE3")

if df.empty:
    st.warning("Selecione pelo menos um horizonte e um ativo.")
    st.stop()

df_faixa = df.groupby(["Pontos_IFNC", "Faixa_Spot_%", "Tipo"]).agg(GEX_M=("GEX_M", "sum"), DEX_M=("DEX_M", "sum"), OI_Abs=("OI_Abs", "sum"), IV_Media=("IV_%", "mean")).reset_index()
df_calls = df_faixa[df_faixa["Tipo"] == "Call"].set_index("Pontos_IFNC")
df_puts = df_faixa[df_faixa["Tipo"] == "Put"].set_index("Pontos_IFNC")
net_faixa = df.groupby("Pontos_IFNC")["GEX_M"].sum().sort_index()

net_gex = df["GEX_M"].sum()
cw_pts = int(df_calls["GEX_M"].idxmax()) if not df_calls.empty else int(ifnc_ref)
cw_pct = df_calls.loc[cw_pts, "Faixa_Spot_%"] if not df_calls.empty else 0.0
pw_pts = int(df_puts["GEX_M"].idxmin()) if not df_puts.empty else int(ifnc_ref)
pw_pct = df_puts.loc[pw_pts, "Faixa_Spot_%"] if not df_puts.empty else 0.0
gf_pts = int(net_faixa.abs().idxmin())
mp_pts = calcular_max_pain(df)
oi_call_tot = df[df["Tipo"] == "Call"]["OI_Abs"].sum()
oi_put_tot = df[df["Tipo"] == "Put"]["OI_Abs"].sum()
pcr = (oi_put_tot / oi_call_tot) if oi_call_tot > 0 else 0.0

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Net GEX", f"R$ {net_gex:,.1f} M", delta="Vol Comprimida" if net_gex >= 0 else "Vol Expansiva")
c2.metric("Call Wall", f"{cw_pts:,}".replace(",", "."), delta=f"{cw_pct:+.1f}%")
c3.metric("Put Wall", f"{pw_pts:,}".replace(",", "."), delta=f"{pw_pct:+.1f}%")
c4.metric("Gamma Flip", f"{gf_pts:,}".replace(",", "."), delta=f"{((gf_pts/ifnc_ref)-1)*100:+.1f}%")
c5.metric("Max Pain", f"{mp_pts:,}".replace(",", "."), delta=f"{((mp_pts/ifnc_ref)-1)*100:+.1f}%")
c6.metric("Put/Call Ratio", f"{pcr:.2f}", delta="Defensivo" if pcr > 1 else "Otimista")

st.divider()

tab1, tab2, tab3 = st.tabs(("⚡ Gamma & Delta Exposure", "📊 Open Interest (OI)", "📈 Volatility Skew"))

layout_base = dict(
    paper_bgcolor="#0B0E14",
    plot_bgcolor="#131722",
    font=dict(color="#E2E8F0", size=12),
    xaxis=dict(gridcolor="#1E222D", zerolinecolor="#475569"),
    yaxis=dict(gridcolor="#1E222D", zerolinecolor="#475569"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    margin=dict(l=10, r=15, t=55, b=15)
)

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        fig_gex = go.Figure()
        fig_gex.add_trace(go.Bar(y=df_calls.index, x=df_calls["GEX_M"], name="Call GEX", orientation="h", marker_color="#00E676"))
        fig_gex.add_trace(go.Bar(y=df_puts.index, x=df_puts["GEX_M"], name="Put GEX", orientation="h", marker_color="#FF1744"))
        fig_gex.add_trace(go.Scatter(y=net_faixa.index, x=net_faixa.values, name="Net GEX", mode="lines+markers", line=dict(color="#00E5FF", width=2.5)))
        fig_gex.add_hline(y=ifnc_ref, line_dash="solid", line_color="#FFD600", line_width=2, annotation_text=f"Spot {int(ifnc_ref)}")
        fig_gex.add_hline(y=gf_pts, line_dash="dash", line_color="#00E5FF", annotation_text=f"Flip {gf_pts}")
        fig_gex.update_layout(title="Gamma Exposure (GEX) — Pontos IFNC", xaxis_title="R$ Milhoes", yaxis_title="Pontos IFNC", barmode="relative", height=520, **layout_base)
        st.plotly_chart(fig_gex, use_container_width=True)

    with col2:
        fig_dex = go.Figure()
        fig_dex.add_trace(go.Bar(y=df_calls.index, x=df_calls["DEX_M"], name="Call DEX", orientation="h", marker_color="#2979FF"))
        fig_dex.add_trace(go.Bar(y=df_puts.index, x=df_puts["DEX_M"], name="Put DEX", orientation="h", marker_color="#FF9100"))
        fig_dex.add_hline(y=ifnc_ref, line_dash="solid", line_color="#FFD600", line_width=2, annotation_text=f"Spot {int(ifnc_ref)}")
        fig_dex.update_layout(title="Delta Exposure (DEX) — Pontos IFNC", xaxis_title="R$ Milhoes", yaxis_title="Pontos IFNC", barmode="relative", height=520, **layout_base)
        st.plotly_chart(fig_dex, use_container_width=True)

with tab2:
    fig_oi = go.Figure()
    fig_oi.add_trace(go.Bar(x=df_calls.index, y=df_calls["OI_Abs"], name="Calls OI", marker_color="#00E676"))
    fig_oi.add_trace(go.Bar(x=df_puts.index, y=df_puts["OI_Abs"], name="Puts OI", marker_color="#FF1744"))
    fig_oi.add_vline(x=ifnc_ref, line_dash="solid", line_color="#FFD600", annotation_text="Spot")
    fig_oi.add_vline(x=mp_pts, line_dash="dash", line_color="#AA00FF", annotation_text=f"Max Pain {mp_pts}")
    fig_oi.update_layout(title="Mapa de Open Interest por Nivel do IFNC", xaxis_title="Pontos IFNC", yaxis_title="Contratos", barmode="group", height=460, **layout_base)
    st.plotly_chart(fig_oi, use_container_width=True)

with tab3:
    fig_vol = go.Figure()
    fig_vol.add_trace(go.Scatter(x=df_calls.index, y=df_calls["IV_Media"], mode="lines+markers", name="IV Calls (%)", line=dict(color="#00E676", width=3)))
    fig_vol.add_trace(go.Scatter(x=df_puts.index, y=df_puts["IV_Media"], mode="lines+markers", name="IV Puts (%)", line=dict(color="#FF1744", width=3)))
    fig_vol.add_vline(x=ifnc_ref, line_dash="solid", line_color="#FFD600", annotation_text="ATM")
    fig_vol.update_layout(title="Curva de Volatilidade Implicita (Skew IFNC)", xaxis_title="Pontos IFNC", yaxis_title="IV (%)", height=460, **layout_base)
    st.plotly_chart(fig_vol, use_container_width=True)

st.subheader("🏦 Decomposicao por Ativo")
df_resumo = df.groupby("Ativo").agg(Spot=("Spot", "first"), Net_GEX_M=("GEX_M", "sum"), Net_DEX_M=("DEX_M", "sum"), OI_Total=("OI_Abs", "sum"), IV_Media=("IV_%", "mean")).reset_index()
st.dataframe(df_resumo.style.format({"Spot": "R$ {:.2f}", "Net_GEX_M": "R$ {:,.2f} M", "Net_DEX_M": "R$ {:,.2f} M", "OI_Total": "{:,.0f}", "IV_Media": "{:.1f}%"}), use_container_width=True, hide_index=True)
