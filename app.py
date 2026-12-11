import os
import datetime
import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
import plotly.graph_objects as go
import yfinance as yf

st.set_page_config(
    page_title="Monitor IFNC Mobile",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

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

    # Busca pontuacao ao vivo do Indice IFNC
    ifnc_pts = 14500.0
    for simb_ifnc in ("^IFNC.SA", "IFNC11.SA"):
        try:
            hist_idx = yf.Ticker(simb_ifnc).history(period="1d")
            if not hist_idx.empty:
                val = float(hist_idx["Close"].iloc[-1])
                if val > 1000:
                    ifnc_pts = val
                    break
        except Exception:
            pass

    return spots, ifnc_pts

def carregar_dados(taxa_selic, choque_spot_pct):
    spots_live, ifnc_base = buscar_cotacoes_ao_vivo()
    ifnc_atual = ifnc_base * (1 + choque_spot_pct / 100.0)
    arquivo_b3 = "cadeia_ifnc_b3.parquet"

    if os.path.exists(arquivo_b3):
        df_b3 = pd.read_parquet(arquivo_b3)
        data_ref = df_b3["Data_Ref"].iloc[0] if "Data_Ref" in df_b3.columns else "B3"
        hoje = pd.Timestamp.today().normalize()
        registros = []

        for _, row in df_b3.iterrows():
            ativo = row["Ativo"]
            if ativo not in spots_live:
                continue
            spot_atual = spots_live[ativo] * (1 + choque_spot_pct / 100.0)
            dte = max(int(np.busday_count(hoje.date(), pd.to_datetime(row["Vencimento"]).date())), 1)
            T = dte / 252.0

            if dte <= 5:
                horizonte = "Day Trade (0-5 DTE)"
            elif dte <= 25:
                horizonte = "Swing Trade (6-25 DTE)"
            else:
                horizonte = "Estruturacao (>25 DTE)"

            strike = float(row["Strike"])
            dist_pct = ((strike / spot_atual) - 1) * 100
            if abs(dist_pct) > 10:
                continue
            faixa = round(dist_pct * 2) / 2
            pontos_ifnc = round(ifnc_atual * (1 + faixa / 100.0))

            iv, delta, gamma = calcular_iv_e_gregas(
                float(row["Premio_Fech"]), float(row["Spot_Fech"]), strike,
                T, taxa_selic, row["Tipo"], ATIVOS_CONFIG[ativo]["iv_base"]
            )
            oi = int(row["OI_Abs"])
            sinal = 1 if row["Tipo"] == "Call" else -1
            gex = (sinal * oi * gamma * (spot_atual ** 2) * 0.01) / 1e6
            dex = (oi * delta * spot_atual) / 1e6

            registros.append({
                "Ativo": ativo, "Spot": spot_atual, "Tipo": row["Tipo"],
                "DTE": dte, "Horizonte": horizonte, "Strike": strike,
                "Faixa_Spot_%": faixa, "Pontos_IFNC": pontos_ifnc,
                "OI_Abs": oi, "IV_%": iv * 100,
                "Delta": delta, "DEX_M": dex, "GEX_M": gex
            })
        if registros:
            return pd.DataFrame(registros), ifnc_atual, f"Dados Reais B3 ({data_ref}) + Cotacoes Live"

    np.random.seed(42)
    registros = []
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
                for tipo, mult in [("Call", 1.2 if m >= 0 else 0.6), ("Put", 1.3 if m <= 0 else 0.5)]:
                    oi = int(np.random.poisson(liq * mult))
                    if oi == 0:
                        continue
                    d1 = (np.log(spot_atual / strike) + (taxa_selic + 0.5 * iv ** 2) * T) / (iv * np.sqrt(T))
                    gamma = norm.pdf(d1) / (spot_atual * iv * np.sqrt(T))
                    delta = norm.cdf(d1) if tipo == "Call" else norm.cdf(d1) - 1.0
                    sinal = 1 if tipo == "Call" else -1
                    registros.append({
                        "Ativo": ativo, "Spot": spot_atual, "Tipo": tipo, "DTE": dte,
                        "Horizonte": horizonte, "Strike": strike,
                        "Faixa_Spot_%": faixa, "Pontos_IFNC": pontos_ifnc,
                        "OI_Abs": oi, "IV_%": iv * 100, "Delta": delta,
                        "DEX_M": (oi * delta * spot_atual) / 1e6,
                        "GEX_M": (sinal * oi * gamma * (spot_atual ** 2) * 0.01) / 1e6
                    })
    return pd.DataFrame(registros), ifnc_atual, "Modo Simulacao + Cotacoes Live"

# --- CONTROLES ---
st.sidebar.header("Filtros IFNC")
horizontes = st.sidebar.multiselect(
    "Horizonte:",
    ["Day Trade (0-5 DTE)", "Swing Trade (6-25 DTE)", "Estruturacao (>25 DTE)"],
    default=["Day Trade (0-5 DTE)", "Swing Trade (6-25 DTE)"]
)
ativos = st.sidebar.multiselect("Ativos:", list(ATIVOS_CONFIG.keys()), default=list(ATIVOS_CONFIG.keys()))
ifnc_manual = st.sidebar.number_input("Sobrescrever Pontos IFNC (0 = auto):", min_value=0, max_value=50000, value=0, step=50)
choque = st.sidebar.slider("Ajuste Manual Spot (%):", -5.0, 5.0, 0.0, 0.25)
selic = st.sidebar.slider("Selic (% a.a.):", 8.0, 16.0, 12.25, 0.25) / 100.0
if st.sidebar.button("Atualizar Cotacoes Agora"):
    st.cache_data.clear()

df_raw, ifnc_auto, status_fonte = carregar_dados(selic, choque)
ifnc_ref = float(ifnc_manual) if ifnc_manual > 0 else ifnc_auto

# Recalcula pontos exatos caso usuario informe pontuacao manual do Profit na rua
df_raw["Pontos_IFNC"] = (ifnc_ref * (1 + df_raw["Faixa_Spot_%"] / 100.0)).round(0).astype(int)

df = df_raw[(df_raw["Horizonte"].isin(horizontes)) & (df_raw["Ativo"].isin(ativos)) & (df_raw["Faixa_Spot_%"].between(-8.0, 8.0))]

st.title("📊 Monitor IFNC — Pontos & Gregas")
st.caption(f"IFNC Base: {ifnc_ref:,.0f} pts | {status_fonte}")

if df.empty:
    st.warning("Ajuste os filtros na barra lateral.")
    st.stop()

df_faixa = df.groupby(["Pontos_IFNC", "Faixa_Spot_%", "Tipo"]).agg(
    GEX_M=("GEX_M", "sum"), DEX_M=("DEX_M", "sum"),
    OI_Abs=("OI_Abs", "sum"), IV_Media=("IV_%", "mean")
).reset_index()

df_calls = df_faixa[df_faixa["Tipo"] == "Call"].set_index("Pontos_IFNC")
df_puts = df_faixa[df_faixa["Tipo"] == "Put"].set_index("Pontos_IFNC")
net_faixa = df.groupby("Pontos_IFNC")["GEX_M"].sum().sort_index()

net_gex = df["GEX_M"].sum()
cw_pts = int(df_calls["GEX_M"].idxmax()) if not df_calls.empty else int(ifnc_ref)
cw_pct = df_calls.loc[cw_pts, "Faixa_Spot_%"] if not df_calls.empty else 0.0
pw_pts = int(df_puts["GEX_M"].idxmin()) if not df_puts.empty else int(ifnc_ref)
pw_pct = df_puts.loc[pw_pts, "Faixa_Spot_%"] if not df_puts.empty else 0.0
gf_pts = int(net_faixa.abs().idxmin())

c1, c2, c3, c4 = st.columns(4)
c1.metric("Net GEX", f"R$ {net_gex:,.1f} M", delta="Vol Baixa (+)" if net_gex >= 0 else "Vol Alta (-)")
c2.metric("Call Wall (Resistencia)", f"{cw_pts:,} pts".replace(",", "."), delta=f"{cw_pct:+.1f}%")
c3.metric("Put Wall (Suporte)", f"{pw_pts:,} pts".replace(",", "."), delta=f"{pw_pct:+.1f}%")
c4.metric("Gamma Flip", f"{gf_pts:,} pts".replace(",", "."), delta=f"Atual: {int(ifnc_ref):,}".replace(",", "."))

tab1, tab2, tab3 = st.tabs(["🎯 GEX & DEX (Pontos)", "📦 Open Interest", "📈 Volatilidade"])

with tab1:
    fig_gex = go.Figure()
    fig_gex.add_trace(go.Bar(y=df_calls.index, x=df_calls["GEX_M"], name="Call GEX", orientation="h", marker_color="#00C805"))
    fig_gex.add_trace(go.Bar(y=df_puts.index, x=df_puts["GEX_M"], name="Put GEX", orientation="h", marker_color="#FF3B30"))
    fig_gex.add_trace(go.Scatter(y=net_faixa.index, x=net_faixa.values, name="Net GEX", mode="lines+markers", line=dict(color="#00D4FF", width=2)))
    fig_gex.add_hline(y=ifnc_ref, line_dash="dash", line_color="yellow", annotation_text=f"IFNC {int(ifnc_ref):,}".replace(",", "."))
    fig_gex.update_layout(title="GEX por Pontuacao do IFNC", yaxis_title="Pontos IFNC", barmode="relative", template="plotly_dark", height=480, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_gex, use_container_width=True)

    fig_dex = go.Figure()
    fig_dex.add_trace(go.Bar(y=df_calls.index, x=df_calls["DEX_M"], name="Call DEX", orientation="h", marker_color="#2E86C1"))
    fig_dex.add_trace(go.Bar(y=df_puts.index, x=df_puts["DEX_M"], name="Put DEX", orientation="h", marker_color="#E67E22"))
    fig_dex.add_hline(y=ifnc_ref, line_dash="dash", line_color="yellow", annotation_text=f"IFNC {int(ifnc_ref):,}".replace(",", "."))
    fig_dex.update_layout(title="DEX por Pontuacao do IFNC", yaxis_title="Pontos IFNC", barmode="relative", template="plotly_dark", height=480, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_dex, use_container_width=True)

with tab2:
    fig_oi = go.Figure()
    fig_oi.add_trace(go.Bar(x=df_calls.index, y=df_calls["OI_Abs"], name="Calls", marker_color="#00C805"))
    fig_oi.add_trace(go.Bar(x=df_puts.index, y=df_puts["OI_Abs"], name="Puts", marker_color="#FF3B30"))
    fig_oi.add_vline(x=ifnc_ref, line_dash="dash", line_color="yellow")
    fig_oi.update_layout(title="Open Interest por Pontuacao do IFNC", xaxis_title="Pontos IFNC", barmode="group", template="plotly_dark", height=420)
    st.plotly_chart(fig_oi, use_container_width=True)

with tab3:
    fig_vol = go.Figure()
    fig_vol.add_trace(go.Scatter(x=df_calls.index, y=df_calls["IV_Media"], mode="lines+markers", name="IV Calls", line=dict(color="#00C805")))
    fig_vol.add_trace(go.Scatter(x=df_puts.index, y=df_puts["IV_Media"], mode="lines+markers", name="IV Puts", line=dict(color="#FF3B30")))
    fig_vol.add_vline(x=ifnc_ref, line_dash="dash", line_color="yellow")
    fig_vol.update_layout(title="Skew de Volatilidade por Pontuacao do IFNC", xaxis_title="Pontos IFNC", template="plotly_dark", height=420)
    st.plotly_chart(fig_vol, use_container_width=True)

st.subheader("🏦 Ativos do IFNC")
df_resumo = df.groupby("Ativo").agg(
    Spot=("Spot", "first"),
    Net_GEX_M=("GEX_M", "sum"),
    Net_DEX_M=("DEX_M", "sum"),
    IV_Media=("IV_%", "mean")
).reset_index()
st.dataframe(df_resumo.style.format({"Spot": "R$ {:.2f}", "Net_GEX_M": "{:,.2f} M", "Net_DEX_M": "{:,.2f} M", "IV_Media": "{:.1f}%"}), use_container_width=True, hide_index=True)
