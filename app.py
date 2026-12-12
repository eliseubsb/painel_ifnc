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

@st.cache_data(ttl=300)
def buscar_historico_ifnc(preco_ref):
    for simb in ("^IFNC.SA", "IFNC11.SA"):
        try:
            h = yf.Ticker(simb).history(period="5d", interval="60m")
            if not h.empty and float(h["Close"].iloc[-1]) > 1000:
                fator = preco_ref / float(h["Close"].iloc[-1])
                return (h["Close"] * fator).round(0).tolist()
        except Exception:
            pass
    np.random.seed(10)
    passos = np.random.normal(0, preco_ref * 0.0035, 35)
    serie = preco_ref - np.cumsum(passos[::-1])[::-1]
    serie[-1] = preco_ref
    return np.round(serie, 0).tolist()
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
st.markdown("### 🏦 MATRIZ DETALHADA POR ATIVO DO IFNC (OI • GEX • VOL • CALL • PUT + FLUXO)")

# Guia Rapido de Leitura no topo da tabela
st.markdown("""
<div style="background-color:#11161D; border:1px solid #232A34; border-radius:8px; padding:12px 16px; margin-bottom:12px; font-size:0.84rem;">
<b style="color:#00E5FF; font-size:0.92rem;">📖 GUIA RAPIDO PARA BATER O OLHO NO PREGAO</b><br><br>
<table style="width:100%; border-collapse:collapse; color:#E2E8F0;">
  <tr style="border-bottom:1px solid #232A34; text-align:left; color:#8B949E;">
    <th style="padding:6px;">Situacao no Painel</th>
    <th style="padding:6px;">O que o Mercado Faz</th>
    <th style="padding:6px;">Postura Operacional</th>
  </tr>
  <tr style="border-bottom:1px solid #1C2128;">
    <td style="padding:6px;"><b>🔵 Muro Passivo (Defesa)</b></td>
    <td style="padding:6px;">Perde forca, deixa pavio nos candles e volta para dentro da faixa.</td>
    <td style="padding:6px;">Operar <b>reversao / retorno a media</b> (nao perseguir rompimento).</td>
  </tr>
  <tr style="border-bottom:1px solid #1C2128;">
    <td style="padding:6px;"><b>🟢/🔴 Abertura Nova (Impulso)</b></td>
    <td style="padding:6px;">Candles cheios, volume crescente e bancos andando juntos.</td>
    <td style="padding:6px;">Operar <b>a favor da tendencia / rompimento</b> (nao ficar na frente do fluxo).</td>
  </tr>
  <tr>
    <td style="padding:6px;"><b>🟡 Realizacao / Exaustao</b></td>
    <td style="padding:6px;">Quem comprou semanas atras esta zerando lucro no alvo.</td>
    <td style="padding:6px;">Realizar lucros parciais e aguardar confirmacao antes de entrar de novo.</td>
  </tr>
</table>
</div>
""", unsafe_allow_html=True)

df_mat = df.copy()
df_mat["Strike_Exato_R$"] = (df_mat["Spot"] * (1 + df_mat["Faixa_Spot_%"] / 100.0)).round(2)

linhas_matriz = list()
for ativo_nome in sorted(df_mat["Ativo"].unique()):
    sub = df_mat[df_mat["Ativo"] == ativo_nome]
    spot_a = float(sub["Spot"].iloc[0])

    sub_c = sub[sub["Tipo"] == "Call"]
    sub_p = sub[sub["Tipo"] == "Put"]

    if not sub_c.empty:
        grp_c = sub_c.groupby("Strike_Exato_R$")["GEX_OI"].sum()
        call_r = float(grp_c.idxmax())
        call_ifnc = int(round(ifnc_ref * (call_r / spot_a)))
        oi_c = int(sub_c["OI"].sum())
        vol_c = int(sub_c["Vol"].sum())
    else:
        call_r, call_ifnc, oi_c, vol_c = spot_a, int(ifnc_ref), 0, 0

    if not sub_p.empty:
        grp_p = sub_p.groupby("Strike_Exato_R$")["GEX_OI"].sum()
        put_r = float(grp_p.idxmin())
        put_ifnc = int(round(ifnc_ref * (put_r / spot_a)))
        oi_p = int(sub_p["OI"].sum())
        vol_p = int(sub_p["Vol"].sum())
    else:
        put_r, put_ifnc, oi_p, vol_p = spot_a, int(ifnc_ref), 0, 0

    oi_tot = max(oi_c + oi_p, 1)
    vol_tot = vol_c + vol_p
    ratio_vo = vol_tot / oi_tot

    if ratio_vo > 0.85 and vol_c > vol_p:
        status_at = "🟢 Abertura Call (Alta)"
    elif ratio_vo > 0.85 and vol_p >= vol_c:
        status_at = "🔴 Abertura Put (Baixa)"
    elif ratio_vo <= 0.45:
        status_at = "🔵 Muro Passivo (Defesa)"
    else:
        status_at = "🟡 Realizacao / Giro"

    linhas_matriz.append({
        "Ativo": ativo_nome,
        "Spot": spot_a,
        "Status_Fluxo": status_at,
        "Call_R$": call_r,
        "Call_IFNC": call_ifnc,
        "Put_R$": put_r,
        "Put_IFNC": put_ifnc,
        "OI_Call": oi_c,
        "OI_Put": oi_p,
        "PCR_OI": round(oi_p / max(oi_c, 1), 2),
        "Vol_Call": vol_c,
        "Vol_Put": vol_p,
        "Net_GEX": float(sub["GEX_OI"].sum()),
        "Net_DEX": float(sub["DEX_OI"].sum()),
        "IV_Media": float(sub["IV_%"].mean())
    })

tabela_ativos = pd.DataFrame(linhas_matriz)

st.dataframe(
    tabela_ativos.style.format({
        "Spot": "R$ {:.2f}",
        "Call_R$": "R$ {:.2f}",
        "Call_IFNC": "{:,.0f} pts",
        "Put_R$": "R$ {:.2f}",
        "Put_IFNC": "{:,.0f} pts",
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
st.markdown("### 📅 GRADE DE VENCIMENTOS SEMANAIS POR ATIVO (1ª SEMANA A SEMANAS SEGUINTES)")
st.caption("Visualizacao isolada por ativo com status do fluxo e pontuacao exata no IFNC para cada semana.")

def rotulo_semana(dte_val):
    if dte_val <= 5:
        return "1ª Semana (Atual)"
    elif dte_val <= 10:
        return "2ª Semana"
    elif dte_val <= 15:
        return "3ª Semana"
    elif dte_val <= 22:
        return "4ª Semana (Mensal)"
    elif dte_val <= 35:
        return "5ª-6ª Semanas"
    else:
        return "Semanas Seguintes (>35d)"

df_vis_sem = df_raw[df_raw["Ativo"].isin(ativos)].copy()

cols_grade = st.columns(2)
lista_ativos_ord = sorted(ativos)

for idx_at, ativo_nome in enumerate(lista_ativos_ord):
    sub_at = df_vis_sem[df_vis_sem["Ativo"] == ativo_nome].copy()
    if sub_at.empty:
        continue

    spot_a = float(sub_at["Spot"].iloc[0])
    sub_at["Semana"] = sub_at["DTE"].apply(rotulo_semana)
    sub_at["Strike_Exato_R$"] = (spot_a * (1 + sub_at["Faixa_Spot_%"] / 100.0)).round(2)

    ordem_semanas = (
        sub_at.groupby("Semana")["DTE"]
        .min()
        .sort_values()
        .index
        .tolist()
    )

    linhas_at = list()
    for sem_nome in ordem_semanas:
        sub_s = sub_at[sub_at["Semana"] == sem_nome]
        dte_s = int(sub_s["DTE"].min())

        sub_c = sub_s[sub_s["Tipo"] == "Call"]
        sub_p = sub_s[sub_s["Tipo"] == "Put"]

        if not sub_c.empty:
            grp_c = sub_c.groupby("Strike_Exato_R$")["GEX_OI"].sum()
            strike_cw = float(grp_c.idxmax())
            ifnc_cw = int(round(ifnc_ref * (strike_cw / spot_a)))
            oi_c = int(sub_c["OI"].sum())
            vol_c = int(sub_c["Vol"].sum())
        else:
            strike_cw, ifnc_cw, oi_c, vol_c = spot_a, int(ifnc_ref), 0, 0

        if not sub_p.empty:
            grp_p = sub_p.groupby("Strike_Exato_R$")["GEX_OI"].sum()
            strike_pw = float(grp_p.idxmin())
            ifnc_pw = int(round(ifnc_ref * (strike_pw / spot_a)))
            oi_p = int(sub_p["OI"].sum())
            vol_p = int(sub_p["Vol"].sum())
        else:
            strike_pw, ifnc_pw, oi_p, vol_p = spot_a, int(ifnc_ref), 0, 0

        oi_sem_tot = max(oi_c + oi_p, 1)
        vol_sem_tot = vol_c + vol_p
        ratio_sem = vol_sem_tot / oi_sem_tot

        if ratio_sem > 0.85 and vol_c > vol_p:
            status_sem = "🟢 Abertura Call"
        elif ratio_sem > 0.85 and vol_p >= vol_c:
            status_sem = "🔴 Abertura Put"
        elif ratio_sem <= 0.45:
            status_sem = "🔵 Muro Passivo"
        else:
            status_sem = "🟡 Realizacao / Giro"

        linhas_at.append({
            "Vencimento": sem_nome,
            "DTE": f"{dte_s}d",
            "Status_Fluxo": status_sem,
            "Call_R$": strike_cw,
            "Call_IFNC": ifnc_cw,
            "Put_R$": strike_pw,
            "Put_IFNC": ifnc_pw,
            "OI_Call": oi_c,
            "OI_Put": oi_p,
            "Net_GEX": float(sub_s["GEX_OI"].sum()),
            "IV_%": float(sub_s["IV_%"].mean())
        })

    with cols_grade[idx_at % 2]:
        st.markdown(f"**📌 {ativo_nome}** — Spot Atual: `R$ {spot_a:.2f}`")
        df_ind = pd.DataFrame(linhas_at)
        st.dataframe(
            df_ind.style.format({
                "Call_R$": "R$ {:.2f}",
                "Call_IFNC": "{:,.0f}",
                "Put_R$": "R$ {:.2f}",
                "Put_IFNC": "{:,.0f}",
                "OI_Call": "{:,.0f}",
                "OI_Put": "{:,.0f}",
                "Net_GEX": "R$ {:,.2f} M",
                "IV_%": "{:.1f}%"
            }),
            use_container_width=True,
            hide_index=True
        )

st.write("")
st.markdown("### 🔍 RAIO-X COMPLETO POR STRIKE E SEMANA (TODAS AS REGIOES + STATUS DO FLUXO)")
st.caption("Identifica automaticamente onde ha abertura de posicao nova vs. realizacao de lucro/defesa em cada strike da semana.")

df_det = df_raw[df_raw["Ativo"].isin(ativos)].copy()
df_det["Semana"] = df_det["DTE"].apply(rotulo_semana)

semanas_det_disp = (
    df_det.groupby("Semana")["DTE"]
    .min()
    .sort_values()
    .index
    .tolist()
)

semana_det_escolhida = st.selectbox(
    "Escolha a semana para detalhar todos os strikes de cada acao:",
    semanas_det_disp,
    index=0,
    key="sb_semana_detalhada"
)

def classificar_fluxo_strike(row_s, spot_val):
    oi_t = row_s["OI_Call"] + row_s["OI_Put"]
    vol_t = row_s["Vol_Total"]
    if oi_t == 0:
        return "⚪ Sem Liquidez"
    ratio = vol_t / oi_t
    dist_abs = abs((row_s["Strike_R$"] / spot_val) - 1.0) * 100.0
    if ratio >= 1.1 and dist_abs <= 2.0:
        return "🟢 Abertura Nova (Impulso)"
    elif ratio >= 0.9 and dist_abs > 2.0:
        return "🟡 Realizacao / Exaustao"
    elif ratio < 0.45 and oi_t > 0:
        return "🔵 Muro Passivo (Defesa)"
    return "⚪ Fluxo Regular"

cols_det = st.columns(2)
for idx_d, ativo_nome in enumerate(sorted(ativos)):
    sub_d = df_det[(df_det["Ativo"] == ativo_nome) & (df_det["Semana"] == semana_det_escolhida)].copy()
    if sub_d.empty:
        continue

    spot_a = float(sub_d["Spot"].iloc[0])
    dte_s = int(sub_d["DTE"].min())

    sub_d["Strike_R$"] = (spot_a * (1 + sub_d["Faixa_Spot_%"] / 100.0)).round(2)
    sub_d["Pontos_IFNC_Exato"] = (ifnc_ref * (sub_d["Strike_R$"] / spot_a)).round(0).astype(int)

    calls_d = sub_d[sub_d["Tipo"] == "Call"].groupby(["Strike_R$", "Pontos_IFNC_Exato"]).agg(
        OI_Call=("OI", "sum"),
        GEX_Call=("GEX_OI", "sum"),
        Vol_Call=("Vol", "sum")
    )
    puts_d = sub_d[sub_d["Tipo"] == "Put"].groupby(["Strike_R$", "Pontos_IFNC_Exato"]).agg(
        OI_Put=("OI", "sum"),
        GEX_Put=("GEX_OI", "sum"),
        Vol_Put=("Vol", "sum")
    )
    iv_d = sub_d.groupby(["Strike_R$", "Pontos_IFNC_Exato"])["IV_%"].mean().rename("IV_%")

    grade_full = calls_d.join(puts_d, how="outer").join(iv_d).fillna(0).reset_index()
    grade_full["Net_GEX"] = grade_full["GEX_Call"] + grade_full["GEX_Put"]
    grade_full["Vol_Total"] = grade_full["Vol_Call"] + grade_full["Vol_Put"]
    grade_full["Status_Fluxo"] = grade_full.apply(lambda r: classificar_fluxo_strike(r, spot_a), axis=1)
    grade_full = grade_full.sort_values("Strike_R$", ascending=False)

    with cols_det[idx_d % 2]:
        st.markdown(f"**🔎 {ativo_nome} (Todos os Strikes)** — Spot: `R$ {spot_a:.2f}` | `{semana_det_escolhida} ({dte_s}d)`")
        st.dataframe(
            grade_full[["Strike_R$", "Pontos_IFNC_Exato", "Status_Fluxo", "OI_Call", "OI_Put", "GEX_Call", "GEX_Put", "Net_GEX", "Vol_Total", "IV_%"]].style.format({
                "Strike_R$": "R$ {:.2f}",
                "Pontos_IFNC_Exato": "{:,.0f}",
                "OI_Call": "{:,.0f}",
                "OI_Put": "{:,.0f}",
                "GEX_Call": "{:+.2f} M",
                "GEX_Put": "{:+.2f} M",
                "Net_GEX": "{:+.2f} M",
                "Vol_Total": "{:,.0f}",
                "IV_%": "{:.1f}%"
            }),
            use_container_width=True,
            hide_index=True,
            height=300
        )
st.write("")
st.markdown("### 📊 MAPA VISUAL CONSOLIDADO DAS TABELAS NO PRECO DO IFNC (SOMA DE TODOS OS ATIVOS)")
st.caption("Agrupa e soma o volume positivo e negativo de todas as acoes na mesma faixa de pontuacao do IFNC para a semana selecionada.")

col_sel1, col_sel2 = st.columns(2)
with col_sel1:
    opcoes_ativo_mv = ["TODOS OS ATIVOS SOMADOS (IFNC Consolidado)"] + sorted(ativos)
    ativo_mapa = st.selectbox(
        "Escopo dos Ativos:",
        opcoes_ativo_mv,
        index=0,
        key="sb_ativo_mapa_visual"
    )
with col_sel2:
    semanas_mapa_opcoes = ["Todos os Vencimentos"] + semanas_det_disp
    semana_mapa = st.selectbox(
        "Escolha o Vencimento Semanal:",
        semanas_mapa_opcoes,
        index=1 if len(semanas_mapa_opcoes) > 1 else 0,
        key="sb_semana_mapa_visual"
    )

df_mv = df_det[df_det["Ativo"].isin(ativos)].copy()
if ativo_mapa != "TODOS OS ATIVOS SOMADOS (IFNC Consolidado)":
    df_mv = df_mv[df_mv["Ativo"] == ativo_mapa]

if semana_mapa != "Todos os Vencimentos":
    df_mv = df_mv[df_mv["Semana"] == semana_mapa]

if df_mv.empty:
    st.info("Sem dados disponiveis para essa combinacao.")
else:
    # Converte cada strike de cada acao para a pontuacao exata no IFNC e agrupa em degraus de 100 pts para somar os bancos
    df_mv["Strike_R$"] = (df_mv["Spot"] * (1 + df_mv["Faixa_Spot_%"] / 100.0)).round(2)
    df_mv["Pontos_IFNC_Exato"] = df_mv["Spot"] * 0 + ifnc_ref * (df_mv["Strike_R$"] / df_mv["Spot"])
    df_mv["Nivel_IFNC_100"] = (df_mv["Pontos_IFNC_Exato"] / 100.0).round(0).astype(int) * 100

    # Filtra a faixa relevante ao redor do Spot (-6% a +6%)
    lim_inf_mv = ifnc_ref * 0.94
    lim_sup_mv = ifnc_ref * 1.06
    df_mv = df_mv[df_mv["Nivel_IFNC_100"].between(lim_inf_mv, lim_sup_mv)]

    # Separa Volume Positivo (Calls / Comprador) e Volume Negativo (Puts / Vendedor) em cada nivel
    df_mv["Vol_Positivo"] = np.where(df_mv["Tipo"] == "Call", df_mv["Vol"], 0)
    df_mv["Vol_Negativo"] = np.where(df_mv["Tipo"] == "Put", -df_mv["Vol"], 0)
    df_mv["OI_Positivo"] = np.where(df_mv["Tipo"] == "Call", df_mv["OI"], 0)
    df_mv["OI_Negativo"] = np.where(df_mv["Tipo"] == "Put", -df_mv["OI"], 0)

    grp_mv = df_mv.groupby("Nivel_IFNC_100").agg(
        DEX_OI=("DEX_OI", "sum"), DEX_Vol=("DEX_Vol", "sum"),
        GEX_OI=("GEX_OI", "sum"), GEX_Vol=("GEX_Vol", "sum"),
        Vol_Pos=("Vol_Positivo", "sum"), Vol_Neg=("Vol_Negativo", "sum"),
        OI_Pos=("OI_Positivo", "sum"), OI_Neg=("OI_Negativo", "sum")
    ).reset_index().sort_values("Nivel_IFNC_100")

    y_labels_mv = [f"{int(p):,} pts".replace(",", ".") for p in grp_mv["Nivel_IFNC_100"]]
    spot_idx_mv = int(np.abs(grp_mv["Nivel_IFNC_100"] - ifnc_ref).argmin())
    spot_txt_mv = f"SPOT: {int(ifnc_ref):,} pts".replace(",", ".")

    layout_mv = dict(
        paper_bgcolor="#090C10", plot_bgcolor="#0D1117",
        font=dict(color="#F8FAFC", size=12),
        barmode="overlay", showlegend=False, height=520,
        xaxis=dict(gridcolor="#1C2128", zerolinecolor="#475569", tickfont=dict(size=11, color="#CBD5E1")),
        yaxis=dict(gridcolor="#1C2128", type="category", tickfont=dict(size=12, color="#FFFFFF")),
        margin=dict(l=75, r=15, t=45, b=25)
    )

    m_col1, m_col2, m_col3 = st.columns(3)

    # 1. DELTA FLOW SOMADO (DEX)
    with m_col1:
        fig_mv_d = go.Figure()
        c_d_oi = ["rgba(0, 230, 118, 0.28)" if v >= 0 else "rgba(255, 145, 0, 0.28)" for v in grp_mv["DEX_OI"]]
        c_d_vol = ["#00E676" if v >= 0 else "#FF9100" for v in grp_mv["DEX_Vol"]]
        fig_mv_d.add_trace(go.Bar(y=y_labels_mv, x=grp_mv["DEX_OI"], orientation="h", marker_color=c_d_oi, name="DEX OI"))
        fig_mv_d.add_trace(go.Bar(y=y_labels_mv, x=grp_mv["DEX_Vol"], orientation="h", marker_color=c_d_vol, width=0.45, name="DEX Vol"))
        fig_mv_d.add_hline(y=spot_idx_mv, line_dash="dash", line_color="#00E5FF", line_width=2, annotation_text=spot_txt_mv, annotation_font=dict(color="#00E5FF", size=11))
        fig_mv_d.update_layout(title=dict(text="DELTA FLOW SOMADO (DEX)", font=dict(size=13, color="#FFFFFF")), **layout_mv)
        st.plotly_chart(fig_mv_d, use_container_width=True)

    # 2. GAMA SOMADO (GEX)
    with m_col2:
        fig_mv_g = go.Figure()
        c_g_oi = ["rgba(170, 0, 255, 0.30)" if v >= 0 else "rgba(255, 145, 0, 0.30)" for v in grp_mv["GEX_OI"]]
        c_g_vol = ["#AA00FF" if v >= 0 else "#FF9100" for v in grp_mv["GEX_Vol"]]
        fig_mv_g.add_trace(go.Bar(y=y_labels_mv, x=grp_mv["GEX_OI"], orientation="h", marker_color=c_g_oi, name="GEX OI"))
        fig_mv_g.add_trace(go.Bar(y=y_labels_mv, x=grp_mv["GEX_Vol"], orientation="h", marker_color=c_g_vol, width=0.45, name="GEX Vol"))
        fig_mv_g.add_hline(y=spot_idx_mv, line_dash="dash", line_color="#00E5FF", line_width=2, annotation_text=spot_txt_mv, annotation_font=dict(color="#00E5FF", size=11))
        fig_mv_g.update_layout(title=dict(text="EXPOSICAO GAMA SOMADA (GEX)", font=dict(size=13, color="#FFFFFF")), **layout_mv)
        st.plotly_chart(fig_mv_g, use_container_width=True)

    # 3. VOLUME POSITIVO (CALL) vs NEGATIVO (PUT) SOMADOS POR NIVEL
    with m_col3:
        fig_mv_oi = go.Figure()
        fig_mv_oi.add_trace(go.Bar(y=y_labels_mv, x=grp_mv["OI_Pos"], orientation="h", marker_color="rgba(0, 230, 118, 0.25)", name="OI Call (+)"))
        fig_mv_oi.add_trace(go.Bar(y=y_labels_mv, x=grp_mv["OI_Neg"], orientation="h", marker_color="rgba(255, 23, 68, 0.25)", name="OI Put (-)"))
        fig_mv_oi.add_trace(go.Bar(y=y_labels_mv, x=grp_mv["Vol_Pos"], orientation="h", marker_color="#00E676", width=0.45, name="Vol Call (+)"))
        fig_mv_oi.add_trace(go.Bar(y=y_labels_mv, x=grp_mv["Vol_Neg"], orientation="h", marker_color="#FF1744", width=0.45, name="Vol Put (-)"))
        fig_mv_oi.add_hline(y=spot_idx_mv, line_dash="dash", line_color="#00E5FF", line_width=2, annotation_text=spot_txt_mv, annotation_font=dict(color="#00E5FF", size=11))
        fig_mv_oi.update_layout(title=dict(text="VOLUME & OI: CALL (+) vs PUT (-)", font=dict(size=13, color="#FFFFFF")), **layout_mv)
        st.plotly_chart(fig_mv_oi, use_container_width=True)

    # Identifica os 3 niveis criticos somados para gerar a legenda de acao abaixo dos graficos
    nivel_topo_pos = int(grp_mv.loc[grp_mv["GEX_OI"].idxmax(), "Nivel_IFNC_100"])
    nivel_fundo_neg = int(grp_mv.loc[grp_mv["GEX_OI"].idxmin(), "Nivel_IFNC_100"])
    grp_mv["Vol_Abs_Total"] = grp_mv["Vol_Pos"] + grp_mv["Vol_Neg"].abs()
    nivel_maior_vol = int(grp_mv.loc[grp_mv["Vol_Abs_Total"].idxmax(), "Nivel_IFNC_100"])

    leg1, leg2, leg3 = st.columns(3)
    with leg1:
        st.markdown(f"""<div class="legend-box" style="border: 1px solid #00E676;">
        <b style="color:#00E676;">▲ SE O PRECO CHEGAR EM {nivel_topo_pos:,} PTS (BARREIRA POSITIVA)</b><br><br>
        • <b>O que significa:</b> Soma maxima de <i>Long Gamma</i> e Calls dos bancos.<br>
        • <b>Possivel acao:</b> Ao tocar <b>{nivel_topo_pos:,} pts</b>, os dealers vendem acoes para travar hedge, gerando <b>rejeicao / realizacao de lucro</b>. Busque sinais de exaustao para vendas curtas ou realize parciais de compra.<br>
        • <b>Excecao:</b> Se romper com barra verde solida grande (Vol Call &gt; OI), entra em <i>Squeeze</i> de alta.
        </div>""".replace(",", "."), unsafe_allow_html=True)

    with leg2:
        st.markdown(f"""<div class="legend-box" style="border: 1px solid #FF1744;">
        <b style="color:#FF1744;">▼ SE O PRECO CHEGAR EM {nivel_fundo_neg:,} PTS (BARREIRA NEGATIVA)</b><br><br>
        • <b>O que significa:</b> Maior concentracao somada de Puts e <i>Short Gamma</i> dos bancos.<br>
        • <b>Possivel acao:</b> Se encostar em <b>{nivel_fundo_neg:,} pts</b> e deixar pavio inferior, indica <b>zeragem de Puts / recompra dos dealers</b> (gatilho de repique).<br>
        • <b>Perigo:</b> Se perder <b>{nivel_fundo_neg:,} pts</b> com barra vermelha solida longa, o hedge vendedor acelera a queda.
        </div>""".replace(",", "."), unsafe_allow_html=True)

    with leg3:
        st.markdown(f"""<div class="legend-box" style="border: 1px solid #FFD600;">
        <b style="color:#FFD600;">⚡ MAIOR FLUXO ATIVO EM {nivel_maior_vol:,} PTS (VOL/OI)</b><br><br>
        • <b>Como ler as barras:</b> Barra <b>translucida</b> = OI acumulado (Muro Passivo). Barra <b>solida</b> = Volume negociado na semana (Abertura Nova).<br>
        • <b>Decisao em {nivel_maior_vol:,} pts:</b> E onde os bancos concentram a maior briga atual. Se a barra solida ultrapassar a translucida, opere <b>a favor do rompimento</b>; se for menor, opere <b>defesa na faixa</b>.
        </div>""".replace(",", "."), unsafe_allow_html=True)

st.write("")
st.markdown("### 📈 PROJECAO NO GRAFICO DO IFNC (ESCALA DE PRECO ESTILO PROFIT)")

hist_ifnc = buscar_historico_ifnc(ifnc_ref)
n_hist = len(hist_ifnc)
eixo_x_hist = list(range(-n_hist + 1, 1))

iv_media_setor = df["IV_%"].mean() / 100.0
dte_medio = max(df["DTE"].mean(), 1)
mov_esperado_pts = ifnc_ref * iv_media_setor * np.sqrt(dte_medio / 252.0)
banda_sup = int(round(ifnc_ref + mov_esperado_pts))
banda_inf = int(round(ifnc_ref - mov_esperado_pts))

eixo_x_fut = list(range(0, 16))
proj_alta = [ifnc_ref + (cw_pts - ifnc_ref) * (i / 15.0) for i in range(16)]
proj_baixa = [ifnc_ref + (pw_pts - ifnc_ref) * (i / 15.0) for i in range(16)]
proj_alvo_gex = [ifnc_ref + (gf_pts - ifnc_ref) * (i / 15.0) for i in range(16)]

fig_profit = go.Figure()

fig_profit.add_trace(go.Scatter(
    x=eixo_x_fut + eixo_x_fut[::-1],
    y=[ifnc_ref + mov_esperado_pts * np.sqrt(i / 15.0) for i in range(16)] +
      [ifnc_ref - mov_esperado_pts * np.sqrt(i / 15.0) for i in range(15, -1, -1)],
    fill="toself", fillcolor="rgba(0, 229, 255, 0.07)",
    line=dict(color="rgba(0,0,0,0)"), name="Cone Volatilidade (1σ)"
))

fig_profit.add_trace(go.Scatter(x=eixo_x_hist, y=hist_ifnc, mode="lines", name="Preco IFNC (Historico)", line=dict(color="#FFFFFF", width=2.5)))
fig_profit.add_trace(go.Scatter(x=eixo_x_fut, y=proj_alta, mode="lines", name=f"Projecao Call Wall ({cw_pts:,})".replace(",", "."), line=dict(color="#00E676", width=2.5, dash="dash")))
fig_profit.add_trace(go.Scatter(x=eixo_x_fut, y=proj_alvo_gex, mode="lines", name=f"Atracao Gamma Flip ({gf_pts:,})".replace(",", "."), line=dict(color="#00E5FF", width=2, dash="dot")))
fig_profit.add_trace(go.Scatter(x=eixo_x_fut, y=proj_baixa, mode="lines", name=f"Projecao Put Wall ({pw_pts:,})".replace(",", "."), line=dict(color="#FF1744", width=2.5, dash="dash")))

fig_profit.add_hline(y=cw_pts, line_dash="solid", line_color="#00E676", line_width=1.5, annotation_text=f"CALL WALL: {cw_pts:,}".replace(",", "."), annotation_position="top left", annotation_font=dict(color="#00E676"))
fig_profit.add_hline(y=ifnc_ref, line_dash="solid", line_color="#FFD600", line_width=2, annotation_text=f"IFNC ATUAL: {int(ifnc_ref):,}".replace(",", "."), annotation_position="top left", annotation_font=dict(color="#FFD600"))
fig_profit.add_hline(y=gf_pts, line_dash="dash", line_color="#00E5FF", line_width=1.2, annotation_text=f"GAMMA FLIP: {gf_pts:,}".replace(",", "."), annotation_position="bottom left", annotation_font=dict(color="#00E5FF"))
fig_profit.add_hline(y=pw_pts, line_dash="solid", line_color="#FF1744", line_width=1.5, annotation_text=f"PUT WALL: {pw_pts:,}".replace(",", "."), annotation_position="bottom left", annotation_font=dict(color="#FF1744"))
fig_profit.add_vline(x=0, line_dash="dot", line_color="#475569", line_width=1.5)

fig_profit.update_layout(
    paper_bgcolor="#090C10", plot_bgcolor="#0D1117",
    font=dict(color="#F8FAFC", size=12),
    height=520,
    xaxis=dict(title="← Passado (Candles) | Agora (0) | Projecao Futura →", gridcolor="#161B22", zeroline=False, showticklabels=False),
    yaxis=dict(side="right", title="Escala de Preco IFNC (Pontos)", gridcolor="#1C2128", tickformat=",.0f", tickfont=dict(size=13, color="#FFFFFF")),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    hovermode="x unified",
    margin=dict(l=15, r=75, t=55, b=25)
)

st.plotly_chart(fig_profit, use_container_width=True)

st.write("")
st.markdown("### 🧭 LEITURA OPERACIONAL DINAMICA — O QUE ESPERAR DO IFNC")

regime_atual = "ESTABILIZADOR (Long Gamma)" if net_gex >= 0 else "ACELERADOR (Short Gamma)"
vies_fluxo = "COMPRADOR (DEX Positivo)" if net_dex >= 0 else "VENDEDOR (DEX Negativo)"
dist_cw = cw_pts - int(ifnc_ref)
dist_pw = int(ifnc_ref) - pw_pts

c_alta, c_baixa, c_virada = st.columns(3)

with c_alta:
    st.markdown(f"""<div class="legend-box" style="border: 1px solid #00E676;">
    <b style="color:#00E676; font-size:0.95rem;">▲ CENARIO DE ALTA (Rumo a {cw_pts:,} pts)</b><br><br>
    • <b>Alvo / Resistencia (Call Wall):</b> <b>{cw_pts:,} pts</b> (+{dist_cw:,} pts do atual).<br>
    • <b>Comportamento Esperado:</b> Regime <b>{regime_atual}</b>; perto de <b>{cw_pts:,} pts</b> os dealers vendem bancos para travar hedge, gerando exaustao.<br>
    • <b>Rompimento (Squeeze):</b> Fechamento acima de <b>{cw_pts:,} pts</b> acelera rumo a <b>{banda_sup:,} pts</b>.
    </div>""".replace(",", "."), unsafe_allow_html=True)

with c_baixa:
    st.markdown(f"""<div class="legend-box" style="border: 1px solid #FF1744;">
    <b style="color:#FF1744; font-size:0.95rem;">▼ CENARIO DE BAIXA (Rumo a {pw_pts:,} pts)</b><br><br>
    • <b>Suporte Principal (Put Wall):</b> <b>{pw_pts:,} pts</b> (-{dist_pw:,} pts do atual).<br>
    • <b>Comportamento Esperado:</b> Acima de <b>{gf_pts:,} pts</b> (Gamma Flip), quedas ate <b>{pw_pts:,} pts</b> encontram recompra passiva dos dealers.<br>
    • <b>Risco de Aceleracao:</b> Perder <b>{pw_pts:,} pts</b> acelera a queda rumo a <b>{banda_inf:,} pts</b>.
    </div>""".replace(",", "."), unsafe_allow_html=True)

with c_virada:
    st.markdown(f"""<div class="legend-box" style="border: 1px solid #00E5FF;">
    <b style="color:#00E5FF; font-size:0.95rem;">⚡ PONTO DE VIRADA & VOLATILIDADE</b><br><br>
    • <b>Gamma Flip ({gf_pts:,} pts):</b> Acima dele o mercado lateraliza; abaixo dele a volatilidade expande.<br>
    • <b>Vies Atual:</b> Fluxo <b>{vies_fluxo}</b> no cone de <b>{banda_inf:,} a {banda_sup:,} pts</b>.<br>
    • <b>Efeito Vanna:</b> Se o DI subir e a IV disparar, barras vermelhas de Vanna geram venda automatica.
    </div>""".replace(",", "."), unsafe_allow_html=True)

st.write("")
st.markdown("### 📟 GERADOR DE INDICADOR PARA O PROFIT PRO (9 NIVEIS REAIS ACIMA + 9 ABAIXO)")
st.caption("Plota nas pontuacoes reais dos strikes das acoes com espacamento minimo de 45 pts para nao encavalar os textos.")

col_p1, col_p2 = st.columns((1, 2))
with col_p1:
    converter_win = st.checkbox("Converter pontos do IFNC para Mini Indice (WIN)?", value=False)
    win_atual = st.number_input("Cotacao Atual WIN (se marcado acima):", min_value=50000, max_value=300000, value=167600, step=50)

fator_conv = (win_atual / ifnc_ref) if converter_win else 1.0
prefixo_idx = "WIN" if converter_win else "IFNC"
regime_str = "LONG GAMMA (REJEICAO)" if net_gex >= 0 else "SHORT GAMMA (ACELERACAO)"

df_tmp = df_raw[df_raw["Ativo"].isin(ativos)].copy()
if "ativo_mapa" in locals() and ativo_mapa != "TODOS OS ATIVOS SOMADOS (IFNC Consolidado)":
    df_tmp = df_tmp[df_tmp["Ativo"] == ativo_mapa]
if "semana_mapa" in locals() and semana_mapa != "Todos os Vencimentos":
    df_tmp["Semana"] = df_tmp["DTE"].apply(rotulo_semana)
    df_tmp = df_tmp[df_tmp["Semana"] == semana_mapa]

df_tmp["Strike_R$"] = (df_tmp["Spot"] * (1 + df_tmp["Faixa_Spot_%"] / 100.0)).round(2)
df_tmp["Nivel_Real"] = (ifnc_ref * (df_tmp["Strike_R$"] / df_tmp["Spot"])).round(0).astype(int)
df_tmp["Vol_Positivo"] = np.where(df_tmp["Tipo"] == "Call", df_tmp["Vol"], 0)
df_tmp["Vol_Negativo"] = np.where(df_tmp["Tipo"] == "Put", -df_tmp["Vol"], 0)

df_export = df_tmp.groupby("Nivel_Real").agg(
    DEX_OI=("DEX_OI", "sum"),
    GEX_OI=("GEX_OI", "sum"),
    Vol_Pos=("Vol_Positivo", "sum"),
    Vol_Neg=("Vol_Negativo", "sum")
).reset_index().sort_values("Nivel_Real")

df_export["Forca_Total"] = df_export["GEX_OI"].abs() * 10 + df_export["DEX_OI"].abs() + (df_export["Vol_Pos"] + df_export["Vol_Neg"].abs()) / 100000.0

def filtrar_sem_sobreposicao(df_sub, min_dist=45):
    selecionados = list()
    ultimo_nivel = None
    for _, row in df_sub.iterrows():
        nv = int(row["Nivel_Real"])
        if ultimo_nivel is None or abs(nv - ultimo_nivel) >= min_dist:
            selecionados.append(row)
            ultimo_nivel = nv
        if len(selecionados) == 9:
            break
    return pd.DataFrame(selecionados)

spot_int = int(round(ifnc_ref))
acima_cand = df_export[df_export["Nivel_Real"] > spot_int].sort_values(["Nivel_Real", "Forca_Total"], ascending=[True, False])
abaixo_cand = df_export[df_export["Nivel_Real"] < spot_int].sort_values(["Nivel_Real", "Forca_Total"], ascending=[False, False])

acima_9 = filtrar_sem_sobreposicao(acima_cand, min_dist=45)
abaixo_9 = filtrar_sem_sobreposicao(abaixo_cand, min_dist=45)

grade_18_niveis = pd.concat([acima_9, abaixo_9]).sort_values("Nivel_Real", ascending=False)
max_forca = max(grade_18_niveis["Forca_Total"].max(), 0.001) if not grade_18_niveis.empty else 1.0

linhas_profit_ntsl = ""
for _, row_p in grade_18_niveis.iterrows():
    nivel_pt = int(round(row_p["Nivel_Real"] * fator_conv))
    gex_v = float(row_p["GEX_OI"])
    dex_v = float(row_p["DEX_OI"])
    vp_k = int(round(row_p["Vol_Pos"] / 1000.0))
    vn_k = int(round(abs(row_p["Vol_Neg"]) / 1000.0))

    if abs(nivel_pt - int(round(cw_pts * fator_conv))) <= 25:
        tag = "CALL WALL"
        cor_ntsl = "clLime"
    elif abs(nivel_pt - int(round(pw_pts * fator_conv))) <= 25:
        tag = "PUT WALL"
        cor_ntsl = "clRed"
    elif abs(nivel_pt - int(round(gf_pts * fator_conv))) <= 25:
        tag = "GAMMA FLIP"
        cor_ntsl = "clAqua"
    elif gex_v >= 0:
        tag = "LONG GEX (+)"
        cor_ntsl = "clFuchsia"
    else:
        tag = "SHORT GEX (-)"
        cor_ntsl = "clYellow"

    espessura = int(np.clip(round((row_p["Forca_Total"] / max_forca) * 4), 1, 4))
    estilo = 0 if espessura >= 3 else 1

    rotulo_completo = f"{nivel_pt} | {tag} | GEX:{gex_v:+.2f}M | DEX:{dex_v:+.2f}M | Vol:+{vp_k}k/-{vn_k}k"
    linhas_profit_ntsl += f'    HorizontalLineCustom({nivel_pt}.0, {cor_ntsl}, {espessura}, {estilo}, "{rotulo_completo}", 8, tpTopRight, 0, 0, 0, 900, 1900);\n'

p_spot_plot = int(round(ifnc_ref * fator_conv))

codigo_ntsl = f"""// =========================================================================
// TERMINAL GAMMA {prefixo_idx} - 9 NIVEIS REAIS ACIMA + 9 ABAIXO (PROFIT)
// Regime: {regime_str} | GEX Liq Total: R$ {net_gex:,.1f}M
// =========================================================================
var
  linesDrawn : boolean;

begin
  Plot({p_spot_plot}.0);
  SetPlotColor(1, clAqua);
  SetPlotWidth(1, 2);

  if (not linesDrawn) then
  begin
{linhas_profit_ntsl}    linesDrawn := true;
  end;
end;"""

with col_p2:
    st.code(codigo_ntsl, language="text")
    st.download_button(
        label="📥 Baixar Codigo Limpo para o Profit (.txt)",
        data=codigo_ntsl,
        file_name=f"Indicador_{prefixo_idx}_Profit.txt",
        mime="text/plain"
    )
