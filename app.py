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
    .stApp { background-color: #090C10; color: #E2E8F0; }
    label[data-testid="stWidgetLabel"] p { color: #E2E8F0 !important; font-weight: 600 !important; }
    .kpi-card {
        background-color: #11161D;
        border: 1px solid #232A34;
        border-radius: 8px;
        padding: 14px 16px;
        height: 100%;
    }
    .kpi-title { color: #8B949E; font-size: 0.78rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }
    .kpi-main { color: #FFFFFF; font-size: 1.55rem; font-weight: 800; margin: 4px 0; }
    .kpi-pill { display: inline-block; background-color: #1B2838; color: #58A6FF; padding: 3px 10px; border-radius: 12px; font-size: 0.80rem; font-weight: 600; }
    .kpi-pill-green { background-color: #122B22; color: #3FB950; }
    .kpi-pill-red { background-color: #2D1619; color: #F85149; }
    .legend-box {
        background-color: #11161D;
        border-radius: 8px;
        padding: 12px 14px;
        font-size: 0.82rem;
        line-height: 1.5;
        height: 100%;
    }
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

def calcular_gregas_completas(premio, S, K, T, r, tipo, iv_fallback):
    T = max(T, 1e-4)
    try:
        iv = brentq(lambda x: preco_bs(S, K, T, r, x, tipo) - premio, 0.05, 2.5, maxiter=40)
    except Exception:
        iv = iv_fallback
    d1 = (np.log(S / K) + (r + 0.5 * iv ** 2) * T) / (iv * np.sqrt(T))
    d2 = d1 - iv * np.sqrt(T)
    pdf_d1 = norm.pdf(d1)
    gamma = pdf_d1 / (S * iv * np.sqrt(T))
    delta = norm.cdf(d1) if tipo == "Call" else norm.cdf(d1) - 1.0
    vanna = -pdf_d1 * (d2 / iv)
    return iv, delta, gamma, vanna

@st.cache_data(ttl=300)
def buscar_cotacoes():
    spots = {}
    for ticker, cfg in ATIVOS_CONFIG.items():
        try:
            hist = yf.Ticker(cfg["yf"]).history(period="1d")
            spots[ticker] = float(hist["Close"].iloc[-1]) if not hist.empty else cfg["spot_fb"]
        except Exception:
            spots[ticker] = cfg["spot_fb"]
    ifnc_pts = 16496.0
    for simb in ("^IFNC.SA", "IFNC11.SA"):
        try:
            hist_idx = yf.Ticker(simb).history(period="1d")
            if not hist_idx.empty and float(hist_idx["Close"].iloc[-1]) > 1000:
                ifnc_pts = float(hist_idx["Close"].iloc[-1])
                break
        except Exception:
            pass
    return spots, ifnc_pts

def carregar_dados(taxa_selic):
    spots_live, ifnc_auto = buscar_cotacoes()
    if os.path.exists("cadeia_ifnc_b3.parquet"):
        df_b3 = pd.read_parquet("cadeia_ifnc_b3.parquet")
        data_ref = df_b3["Data_Ref"].iloc[0] if "Data_Ref" in df_b3.columns else "B3"
        hoje = pd.Timestamp.today().normalize()
        registros = list()
        for _, row in df_b3.iterrows():
            ativo = row["Ativo"]
            if ativo not in spots_live:
                continue
            spot_atual = spots_live[ativo]
            dte = max(int(np.busday_count(hoje.date(), pd.to_datetime(row["Vencimento"]).date())), 1)
            T = dte / 252.0
            horizonte = "Curto Prazo (0-5 DTE)" if dte <= 5 else ("Semanal / Mensal (6-25 DTE)" if dte <= 25 else "Longo Prazo (>25 DTE)")
            strike = float(row["Strike"])
            dist_pct = ((strike / spot_atual) - 1) * 100
            if abs(dist_pct) > 10:
                continue
            faixa = round(dist_pct * 2) / 2
            iv, delta, gamma, vanna = calcular_gregas_completas(float(row["Premio_Fech"]), float(row["Spot_Fech"]), strike, T, taxa_selic, row["Tipo"], ATIVOS_CONFIG[ativo]["iv_base"])
            oi = int(row["OI_Abs"])
            vol_dia = int(row.get("Volume_Dia", max(int(oi * 0.35), 1)))
            sinal = 1 if row["Tipo"] == "Call" else -1
            fator_g = gamma * (spot_atual ** 2) * 0.01 / 1e6
            fator_d = delta * spot_atual / 1e6
            fator_v = vanna * spot_atual * 0.01 / 1e6
            registros.append({
                "Ativo": ativo, "Spot": spot_atual, "Tipo": row["Tipo"], "DTE": dte, "Horizonte": horizonte,
                "Faixa_Spot_%": faixa, "OI": oi, "Vol": vol_dia, "IV_%": iv * 100,
                "DEX_OI": oi * fator_d, "DEX_Vol": vol_dia * fator_d,
                "GEX_OI": sinal * oi * fator_g, "GEX_Vol": sinal * vol_dia * fator_g,
                "Vanna_OI": oi * fator_v, "Vanna_Vol": vol_dia * fator_v
            })
        if registros:
            return pd.DataFrame(registros), ifnc_auto, f"B3 Oficial ({data_ref})"

    np.random.seed(42)
    registros = list()
    for ativo, cfg in ATIVOS_CONFIG.items():
        spot_atual = spots_live[ativo]
        for dte in (3, 12, 22, 45):
            T = dte / 252.0
            horizonte = "Curto Prazo (0-5 DTE)" if dte <= 5 else ("Semanal / Mensal (6-25 DTE)" if dte <= 25 else "Longo Prazo (>25 DTE)")
            for m in np.arange(-0.075, 0.08, 0.005):
                strike = round(spot_atual * (1 + m), 2)
                faixa = round(m * 200) / 2
                iv = np.clip(cfg["iv_base"] - 0.35 * m + 0.8 * (m ** 2), 0.12, 0.80)
                liq = np.exp(-20 * (m ** 2)) * (120000 / spot_atual) * cfg["peso"] * 5
                for tipo, mult in (("Call", 1.2 if m >= 0 else 0.6), ("Put", 1.3 if m <= 0 else 0.5)):
                    oi = int(np.random.poisson(liq * mult))
                    if oi == 0:
                        continue
                    vol_dia = int(oi * np.random.uniform(0.15, 1.4) * (2.5 if abs(m) < 0.015 else 0.4))
                    d1 = (np.log(spot_atual / strike) + (taxa_selic + 0.5 * iv ** 2) * T) / (iv * np.sqrt(T))
                    d2 = d1 - iv * np.sqrt(T)
                    gamma = norm.pdf(d1) / (spot_atual * iv * np.sqrt(T))
                    delta = norm.cdf(d1) if tipo == "Call" else norm.cdf(d1) - 1.0
                    vanna = -norm.pdf(d1) * (d2 / iv)
                    sinal = 1 if tipo == "Call" else -1
                    fator_g = gamma * (spot_atual ** 2) * 0.01 / 1e6
                    fator_d = delta * spot_atual / 1e6
                    fator_v = vanna * spot_atual * 0.01 / 1e6
                    registros.append({
                        "Ativo": ativo, "Spot": spot_atual, "Tipo": tipo, "DTE": dte, "Horizonte": horizonte,
                        "Faixa_Spot_%": faixa, "OI": oi, "Vol": vol_dia, "IV_%": iv * 100,
                        "DEX_OI": oi * fator_d, "DEX_Vol": vol_dia * fator_d,
                        "GEX_OI": sinal * oi * fator_g, "GEX_Vol": sinal * vol_dia * fator_g,
                        "Vanna_OI": oi * fator_v, "Vanna_Vol": vol_dia * fator_v
                    })
    return pd.DataFrame(registros), ifnc_auto, "Sintetico + Live"
st.sidebar.header("⚙️ Filtros Operacionais")
horizontes = st.sidebar.multiselect("Vencimentos:", ("Curto Prazo (0-5 DTE)", "Semanal / Mensal (6-25 DTE)", "Longo Prazo (>25 DTE)"), default=("Curto Prazo (0-5 DTE)", "Semanal / Mensal (6-25 DTE)"))
ativos = st.sidebar.multiselect("Cesta IFNC:", list(ATIVOS_CONFIG.keys()), default=list(ATIVOS_CONFIG.keys()))
selic = st.sidebar.slider("Selic (% a.a.):", 8.0, 16.0, 12.25, 0.25) / 100.0
if st.sidebar.button("Atualizar Cotacoes"):
    st.cache_data.clear()

df_raw, ifnc_auto, fonte_txt = carregar_dados(selic)

top1, top2, top3 = st.columns((1.1, 1.1, 2.2))
with top1:
    ifnc_input = st.number_input("Cotacao Atual IFNC (Pts)", min_value=1000.0, max_value=50000.0, value=float(round(ifnc_auto, 0)), step=50.0)
ifnc_ref = ifnc_input

# Agrupa em faixas de 1.0% para deixar a escala vertical bem espacada e legivel
df_raw["Faixa_Limpa_%"] = df_raw["Faixa_Spot_%"].round(0)
df_raw["Pontos_IFNC"] = (ifnc_ref * (1 + df_raw["Faixa_Limpa_%"] / 100.0)).round(0).astype(int)
df = df_raw[(df_raw["Horizonte"].isin(horizontes)) & (df_raw["Ativo"].isin(ativos)) & (df_raw["Faixa_Limpa_%"].between(-7.0, 7.0))]

if df.empty:
    st.warning("Selecione pelo menos um vencimento e um ativo na barra lateral.")
    st.stop()

grp = df.groupby("Pontos_IFNC").agg(
    DEX_OI=("DEX_OI", "sum"), DEX_Vol=("DEX_Vol", "sum"),
    GEX_OI=("GEX_OI", "sum"), GEX_Vol=("GEX_Vol", "sum"),
    Vanna_OI=("Vanna_OI", "sum"), Vanna_Vol=("Vanna_Vol", "sum"),
    OI=("OI", "sum"), Vol=("Vol", "sum")
).sort_index()

net_gex = grp["GEX_OI"].sum()
net_dex = grp["DEX_OI"].sum()
cw_pts = int(df[df["Tipo"] == "Call"].groupby("Pontos_IFNC")["GEX_OI"].sum().idxmax())
pw_pts = int(df[df["Tipo"] == "Put"].groupby("Pontos_IFNC")["GEX_OI"].sum().idxmin())
gf_pts = int(grp["GEX_OI"].abs().idxmin())

with top2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">SPOT IFNC EQUIVALENTE</div>
        <div class="kpi-main">{int(ifnc_ref):,} pts</div>
        <span class="kpi-pill kpi-pill-green">Fonte: {fonte_txt}</span>
    </div>
    """.replace(",", "."), unsafe_allow_html=True)

with top3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">NIVEIS INSTITUCIONAIS (MAPA DE PRESSAO)</div>
        <div style="font-size:1.10rem; font-weight:700; color:#F8FAFC; margin-top:8px;">
            Gamma Flip: <span style="color:#00E5FF;">{gf_pts:,} pts</span> &nbsp;|&nbsp;
            Call Wall: <span style="color:#00E676;">{cw_pts:,} pts</span> &nbsp;|&nbsp;
            Put Wall: <span style="color:#FF9100;">{pw_pts:,} pts</span>
        </div>
    </div>
    """.replace(",", "."), unsafe_allow_html=True)

st.write("")

r1, r2 = st.columns(2)
with r1:
    regime_g = "MM LONGO (Estabiliza)" if net_gex >= 0 else "MM CURTO (Acelera)"
    pill_g = "kpi-pill-green" if net_gex >= 0 else "kpi-pill-red"
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">MM (GAMA)</div>
        <div class="kpi-main">{regime_g}</div>
        <span class="kpi-pill {pill_g}">GEX liquido: R$ {net_gex:,.1f} milhoes</span>
    </div>
    """, unsafe_allow_html=True)

with r2:
    regime_d = "ALTISTA (Compra)" if net_dex >= 0 else "BAIXISTA (Venda)"
    pill_d = "kpi-pill-green" if net_dex >= 0 else "kpi-pill-red"
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">FLUXO (DELTA)</div>
        <div class="kpi-main">{regime_d}</div>
        <span class="kpi-pill {pill_d}">DEX liquido: R$ {net_dex:,.1f} milhoes</span>
    </div>
    """, unsafe_allow_html=True)

st.markdown("### 🎯 ESTRUTURA GAMA & RISCO + MAPA DE PRESSAO TRIPLA")

y_vals = [f"{p:,}".replace(",", ".") for p in grp.index]
spot_idx = int(np.abs(grp.index - ifnc_ref).argmin())
spot_txt = f"SPOT: {int(ifnc_ref):,}".replace(",", ".")

layout_triplo = dict(
    paper_bgcolor="#090C10", plot_bgcolor="#0D1117",
    font=dict(color="#F8FAFC", size=13),
    barmode="overlay", showlegend=False, height=560,
    xaxis=dict(gridcolor="#1C2128", zerolinecolor="#475569", tickfont=dict(size=12, color="#CBD5E1")),
    yaxis=dict(gridcolor="#1C2128", type="category", tickfont=dict(size=13, color="#FFFFFF")),
    margin=dict(l=65, r=15, t=45, b=25)
)

col_d, col_g, col_v = st.columns(3)

with col_d:
    fig_d = go.Figure()
    cores_d_oi = ["rgba(0, 230, 118, 0.25)" if v >= 0 else "rgba(255, 145, 0, 0.25)" for v in grp["DEX_OI"]]
    cores_d_vol = ["#00E676" if v >= 0 else "#FF9100" for v in grp["DEX_Vol"]]
    fig_d.add_trace(go.Bar(y=y_vals, x=grp["DEX_OI"], orientation="h", marker_color=cores_d_oi, name="OI"))
    fig_d.add_trace(go.Bar(y=y_vals, x=grp["DEX_Vol"], orientation="h", marker_color=cores_d_vol, width=0.45, name="Vol"))
    fig_d.add_hline(y=spot_idx, line_dash="dash", line_color="#00E5FF", line_width=2, annotation_text=spot_txt, annotation_font=dict(color="#00E5FF", size=12))
    fig_d.update_layout(title=dict(text="DELTA FLOW (DEX) • OI + Vol", font=dict(size=14, color="#FFFFFF")), **layout_triplo)
    st.plotly_chart(fig_d, use_container_width=True)

with col_g:
    fig_g = go.Figure()
    cores_g_oi = ["rgba(170, 0, 255, 0.28)" if v >= 0 else "rgba(255, 145, 0, 0.28)" for v in grp["GEX_OI"]]
    cores_g_vol = ["#AA00FF" if v >= 0 else "#FF9100" for v in grp["GEX_Vol"]]
    fig_g.add_trace(go.Bar(y=y_vals, x=grp["GEX_OI"], orientation="h", marker_color=cores_g_oi, name="OI"))
    fig_g.add_trace(go.Bar(y=y_vals, x=grp["GEX_Vol"], orientation="h", marker_color=cores_g_vol, width=0.45, name="Vol"))
    fig_g.add_hline(y=spot_idx, line_dash="dash", line_color="#00E5FF", line_width=2, annotation_text=spot_txt, annotation_font=dict(color="#00E5FF", size=12))
    fig_g.update_layout(title=dict(text="EXPOSICAO GAMA (GEX) • OI + Vol", font=dict(size=14, color="#FFFFFF")), **layout_triplo)
    st.plotly_chart(fig_g, use_container_width=True)

with col_v:
    fig_v = go.Figure()
    cores_v_oi = ["rgba(0, 230, 118, 0.25)" if v >= 0 else "rgba(255, 23, 68, 0.25)" for v in grp["Vanna_OI"]]
    cores_v_vol = ["#00E676" if v >= 0 else "#FF1744" for v in grp["Vanna_Vol"]]
    fig_v.add_trace(go.Bar(y=y_vals, x=grp["Vanna_OI"], orientation="h", marker_color=cores_v_oi, name="OI"))
    fig_v.add_trace(go.Bar(y=y_vals, x=grp["Vanna_Vol"], orientation="h", marker_color=cores_v_vol, width=0.45, name="Vol"))
    fig_v.add_hline(y=spot_idx, line_dash="dash", line_color="#00E5FF", line_width=2, annotation_text=spot_txt, annotation_font=dict(color="#00E5FF", size=12))
    fig_v.update_layout(title=dict(text="VANNA (dDelta/dVol) • OI + Vol", font=dict(size=14, color="#FFFFFF")), **layout_triplo)
    st.plotly_chart(fig_v, use_container_width=True)

l1, l2, l3 = st.columns(3)
with l1:
    st.markdown("""<div class="legend-box" style="border: 1px solid #00E676;">
    <b style="color:#00E676;">▲ DELTA FLOW (DEX)</b><br>
    • <b>Barras Verdes (+):</b> Fluxo altista (predominio comprador).<br>
    • <b>Barras Laranjas (-):</b> Fluxo baixista (predominio vendedor).<br>
    • <b>Camada solida:</b> Fluxo por volume. <b>Translucida:</b> OI estrutural.
    </div>""", unsafe_allow_html=True)
with l2:
    st.markdown("""<div class="legend-box" style="border: 1px solid #AA00FF;">
    <b style="color:#D500F9;">● EXPOSICAO GAMA (GEX)</b><br>
    • <b>Roxo (+):</b> Long Gamma (MM vende forca e compra fraqueza).<br>
    • <b>Laranja (-):</b> Short Gamma (MM compra forca e vende fraqueza).<br>
    • <b>Cruzamento zero:</b> Gamma Flip.
    </div>""", unsafe_allow_html=True)
with l3:
    st.markdown("""<div class="legend-box" style="border: 1px solid #FFD600;">
    <b style="color:#FFD600;">⚡ VANNA (dDelta/dIV)</b><br>
    • <b>Verde (+):</b> Se IV subir, MM compra delta (preco sobe).<br>
    • <b>Vermelho (-):</b> Se IV subir, MM vende delta (preco cai).<br>
    • <b>Critico:</b> Eventos de IV (Payroll, COPOM, Resultados Bancos).
    </div>""", unsafe_allow_html=True)

st.write("")
st.markdown("### 🔥 MOMENTUM REAL — VOL/OI RATIO (URGENCIA DO FLUXO POR STRIKE IFNC)")

df_calls = df[df["Tipo"] == "Call"].groupby("Pontos_IFNC").agg(Vol=("Vol", "sum"), OI=("OI", "sum"))
df_puts = df[df["Tipo"] == "Put"].groupby("Pontos_IFNC").agg(Vol=("Vol", "sum"), OI=("OI", "sum"))
ratio_call = (df_calls["Vol"] / df_calls["OI"].replace(0, 1)).fillna(0)
ratio_put = (df_puts["Vol"] / df_puts["OI"].replace(0, 1)).fillna(0)

fig_mom = go.Figure()
fig_mom.add_trace(go.Bar(x=[f"{p:,}".replace(",", ".") for p in ratio_call.index], y=ratio_call.values, name="CALL Vol/OI", marker_color="#FF1744"))
fig_mom.add_trace(go.Bar(x=[f"{p:,}".replace(",", ".") for p in ratio_put.index], y=ratio_put.values, name="PUT Vol/OI", marker_color="#00E676"))
fig_mom.add_hline(y=7.8, line_dash="dot", line_color="#FF1744", annotation_text="ALERTA MAX (7.8x)")
fig_mom.add_hline(y=2.5, line_dash="dot", line_color="#FFD600", annotation_text="ELEVADO (2.5x)")
fig_mom.update_layout(
    paper_bgcolor="#090C10", plot_bgcolor="#0D1117", font=dict(color="#F8FAFC", size=12),
    barmode="group", height=340, yaxis_title="Vol/OI Ratio",
    xaxis=dict(gridcolor="#1C2128", type="category", tickfont=dict(size=12, color="#FFFFFF")),
    yaxis=dict(gridcolor="#1C2128", tickfont=dict(size=12, color="#CBD5E1")),
    margin=dict(l=15, r=15, t=35, b=20)
)
st.plotly_chart(fig_mom, use_container_width=True)

st.write("")
st.markdown("### 🏦 MATRIZ DETALHADA POR ATIVO DO IFNC (OI • GEX • VOL • CALL • PUT)")

calls_at = df[df["Tipo"] == "Call"].groupby("Ativo").agg(OI_Call=("OI", "sum"), Vol_Call=("Vol", "sum"), GEX_Call=("GEX_OI", "sum"))
puts_at = df[df["Tipo"] == "Put"].groupby("Ativo").agg(OI_Put=("OI", "sum"), Vol_Put=("Vol", "sum"), GEX_Put=("GEX_OI", "sum"))
base_at = df.groupby("Ativo").agg(Spot=("Spot", "first"), Net_GEX=("GEX_OI", "sum"), Net_DEX=("DEX_OI", "sum"), IV_Media=("IV_%", "mean"))

tabela_ativos = base_at.join(calls_at).join(puts_at).fillna(0).reset_index()
tabela_ativos["PCR_OI"] = (tabela_ativos["OI_Put"] / tabela_ativos["OI_Call"].replace(0, 1)).round(2)
st.dataframe(
tabela_ativos[["Ativo", "Spot", "OI_Call", "OI_Put", "PCR_OI", "Vol_Call", "Vol_Put", "Net_GEX", "Net_DEX", "IV_Media"]].style.format({
"Spot": "R$ {:.2f}",
"OI_Call": "{:,.0f}",
"OI_Put": "{:,.0f}",
"PCR_OI": "{:.2f}",
"Vol_Call": "{:,.0f}",
"Vol_Put": "{:,.0f}",
"Net_GEX": "R$ {:,.2f} M",
"Net_DEX": "R$ {:,.2f} M",
"IV_Media": "{:.1f}%"
}),
use_container_width=True,
hide_index=True
)
st.write("")
st.markdown("### 📈 PROJECAO DE CENARIOS & CURVA DE HEDGE NO PRECO DO IFNC")

# Calcula o perfil continuo ao longo da escala de pontos do IFNC
proj = grp.copy().reset_index()
proj["GEX_Acumulado"] = proj["GEX_OI"].cumsum()
proj["Forca_Hedge_MM"] = -proj["GEX_OI"]  # Hedge contrario ao movimento em Long Gamma

# Calcula banda de movimento esperado (1 Desvio Padrao pela IV media)
iv_media_setor = df["IV_%"].mean() / 100.0
dte_medio = max(df["DTE"].mean(), 1)
mov_esperado_pts = ifnc_ref * iv_media_setor * np.sqrt(dte_medio / 252.0)
banda_sup = int(round(ifnc_ref + mov_esperado_pts))
banda_inf = int(round(ifnc_ref - mov_esperado_pts))

fig_proj = go.Figure()

# Zona de movimento esperado (1 Desvio Padrao pela IV das opcoes)
fig_proj.add_vrect(
    x0=banda_inf, x1=banda_sup,
    fillcolor="rgba(0, 229, 255, 0.08)", layer="below", line_width=0,
    annotation_text=f"Range Esperado IV ({banda_inf:,} - {banda_sup:,} pts)".replace(",", "."),
    annotation_position="top left",
    annotation_font=dict(color="#00E5FF", size=11)
)

# Linha 1: Curva Net GEX por Pontuacao do IFNC
fig_proj.add_trace(go.Scatter(
    x=proj["Pontos_IFNC"], y=proj["GEX_OI"],
    mode="lines+markers", name="Net GEX por Nivel (R$ M)",
    line=dict(color="#AA00FF", width=3),
    marker=dict(size=7, color="#D500F9")
))

# Linha 2: Curva DEX Direcional Projetada
fig_proj.add_trace(go.Scatter(
    x=proj["Pontos_IFNC"], y=proj["DEX_OI"],
    mode="lines+markers", name="Pressao Direcional DEX (R$ M)",
    line=dict(color="#00E676", width=2.5, dash="dot"),
    marker=dict(size=6, color="#00E676")
))

# Linha 3: Curva Vanna Projetada
fig_proj.add_trace(go.Scatter(
    x=proj["Pontos_IFNC"], y=proj["Vanna_OI"],
    mode="lines", name="Sensibilidade Vanna (R$ M)",
    line=dict(color="#FFD600", width=2)
))

# Linhas verticais de referencia no preco do IFNC
fig_proj.add_hline(y=0, line_dash="solid", line_color="#475569", line_width=1)
fig_proj.add_vline(x=ifnc_ref, line_dash="dash", line_color="#FFD600", line_width=2, annotation_text=f"IFNC ATUAL: {int(ifnc_ref):,}".replace(",", "."))
fig_proj.add_vline(x=cw_pts, line_dash="dot", line_color="#00E676", annotation_text=f"Call Wall: {cw_pts:,}".replace(",", "."))
fig_proj.add_vline(x=pw_pts, line_dash="dot", line_color="#FF1744", annotation_text=f"Put Wall: {pw_pts:,}".replace(",", "."))

fig_proj.update_layout(
    paper_bgcolor="#090C10", plot_bgcolor="#0D1117",
    font=dict(color="#F8FAFC", size=12),
    height=420,
    xaxis=dict(title="Projecao de Preco do IFNC (Pontos)", gridcolor="#1C2128", tickformat=",.0f", tickfont=dict(size=12, color="#FFFFFF")),
    yaxis=dict(title="Exposicao Financeira Agregada (R$ Milhoes)", gridcolor="#1C2128", zerolinecolor="#475569"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    hovermode="x unified",
    margin=dict(l=15, r=15, t=55, b=20)
)

st.plotly_chart(fig_proj, use_container_width=True)

