import os
import io
import re
import zipfile
import requests
import streamlit as st
import pandas as pd
import numpy as np
from pypdf import PdfReader
from scipy.stats import norm
from scipy.optimize import brentq
import plotly.graph_objects as go
import yfinance as yf

st.set_page_config(page_title="Terminal Gamma IFNC", page_icon="🏦", layout="wide", initial_sidebar_state="collapsed")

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
    .kpi-main { color: #FFFFFF; font-size: 1.50rem; font-weight: 800; margin: 4px 0; }
    .kpi-pill { display: inline-block; background-color: #1B2838; color: #58A6FF; padding: 3px 10px; border-radius: 12px; font-size: 0.80rem; font-weight: 600; }
    .kpi-pill-green { background-color: #122B22; color: #3FB950; }
    .kpi-pill-red { background-color: #2D1619; color: #F85149; }
</style>
""", unsafe_allow_html=True)

ATIVOS_CONFIG = {
    "ITUB4":  {"yf": "ITUB4.SA",  "spot_fb": 38.50, "peso": 0.30, "iv_base": 0.25},
    "B3SA3":  {"yf": "B3SA3.SA",  "spot_fb": 12.80, "peso": 0.20, "iv_base": 0.34},
    "BBDC4":  {"yf": "BBDC4.SA",  "spot_fb": 15.20, "peso": 0.18, "iv_base": 0.31},
    "BPAC11": {"yf": "BPAC11.SA", "spot_fb": 36.00, "peso": 0.14, "iv_base": 0.33},
    "BBAS3":  {"yf": "BBAS3.SA",  "spot_fb": 28.40, "peso": 0.12, "iv_base": 0.26},
    "BBSE3":  {"yf": "BBSE3.SA",  "spot_fb": 34.10, "peso": 0.06, "iv_base": 0.22},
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

def inferir_tipo_b3(ticker, col_tipo=""):
    t = str(col_tipo).upper().strip()
    if "CALL" in t or t == "C" or t == "070":
        return "Call"
    if "PUT" in t or t == "P" or t == "080":
        return "Put"
    tk_clean = str(ticker).upper().strip()
    if len(tk_clean) >= 5 and tk_clean[4] in "ABCDEFGHIJKL":
        return "Call"
    if len(tk_clean) >= 5 and tk_clean[4] in "MNOPQRSTUVWX":
        return "Put"
    return "Call"

@st.cache_data(ttl=180)
def buscar_cotacoes():
    spots = {}
    token_brapi = st.secrets.get("BRAPI_TOKEN", "").strip()
    base_brapi = "/".join(["https://brapi.dev", "api", "quote"])

    if token_brapi:
        for ticker in ATIVOS_CONFIG.keys():
            try:
                r = requests.get(f"{base_brapi}/{ticker}?token={token_brapi}", timeout=5)
                if r.status_code == 200:
                    res = r.json().get("results", [])
                    if res and float(res[0].get("regularMarketPrice") or 0) > 0:
                        spots[ticker] = float(res[0]["regularMarketPrice"])
            except Exception:
                pass

    for ticker, cfg in ATIVOS_CONFIG.items():
        if ticker not in spots:
            try:
                hist = yf.Ticker(cfg["yf"]).history(period="1d")
                spots[ticker] = float(hist["Close"].iloc[-1]) if not hist.empty else cfg["spot_fb"]
            except Exception:
                spots[ticker] = cfg["spot_fb"]

    ifnc_pts = 15200.0
    if token_brapi:
        try:
            r = requests.get(f"{base_brapi}/^IFNC?token={token_brapi}", timeout=5)
            if r.status_code == 200:
                res = r.json().get("results", [])
                if res and float(res[0].get("regularMarketPrice") or 0) > 5000:
                    return spots, float(res[0]["regularMarketPrice"])
        except Exception:
            pass
    try:
        hist_idx = yf.Ticker("^IFNC").history(period="1d")
        if not hist_idx.empty and float(hist_idx["Close"].iloc[-1]) > 5000:
            ifnc_pts = float(hist_idx["Close"].iloc[-1])
    except Exception:
        pass
    return spots, ifnc_pts

def formatar_valor_fin(val_milhoes):
    val_reais = val_milhoes * 1e6
    if abs(val_reais) >= 1e6:
        return f"{val_milhoes:+.2f}M".replace(".", ",")
    elif abs(val_reais) >= 1e3:
        return f"{val_reais / 1e3:+.1f}K".replace(".", ",")
    return f"{val_reais:+.0f}"
def processar_arquivo_b3_ifnc(arquivo_up, spots_live, ifnc_auto, taxa_selic):
    registros = list()
    spots_fech = dict()
    nome_arq = arquivo_up.name.upper()
    mapa_prefixo = {k[:4]: k for k in ATIVOS_CONFIG.keys()}
    hoje = pd.Timestamp.today().normalize()
    data_arq = hoje.strftime("%d/%m/%Y")

    if nome_arq.endswith(".ZIP"):
        with zipfile.ZipFile(io.BytesIO(arquivo_up.read())) as z:
            nome_txt = [f for f in z.namelist() if f.upper().endswith(".TXT")][0]
            linhas = z.open(nome_txt).read().decode("latin1").splitlines()

        for linha in linhas:
            if linha.startswith("00"):
                raw_dt = linha[23:31]
                data_arq = f"{raw_dt[6:8]}/{raw_dt[4:6]}/{raw_dt[0:4]}"
            if not linha.startswith("01"):
                continue
            ticker = linha[12:24].strip()
            tp_merc = linha[24:27].strip()
            preco_fech = int(linha[108:121]) / 100.0
            vol_contratos = int(linha[152:170])
            strike = int(linha[188:201]) / 100.0
            vencimento = linha[202:210].strip()

            if tp_merc == "010" and ticker in ATIVOS_CONFIG:
                spots_fech[ticker] = preco_fech

            pref = ticker[:4]
            if tp_merc in ("070", "080") and pref in mapa_prefixo:
                registros.append({
                    "Ativo": mapa_prefixo[pref], "Tipo": "Call" if tp_merc == "070" else "Put",
                    "Strike": strike, "Vencimento": pd.to_datetime(vencimento, format="%Y%m%d"),
                    "Premio_Fech": max(preco_fech, 0.01), "OI_Abs": max(vol_contratos, 1), "Volume_Dia": vol_contratos
                })
        fonte_label = f"B3 Oficial ZIP ({data_arq})"

    elif nome_arq.endswith(".CSV"):
        texto_csv = arquivo_up.read().decode("latin1", errors="ignore")
        sep_csv = ";" if texto_csv.count(";") >= texto_csv.count(",") else ","
        linhas_csv = texto_csv.splitlines()
        skip_rows = 0
        for idx_l, l_txt in enumerate(linhas_csv[:15]):
            l_up = l_txt.upper()
            if ("TICKER" in l_up or "CODIGO" in l_up or "INSTRUMENTO" in l_up) and ("STRIKE" in l_up or "EXERCICIO" in l_up):
                skip_rows = idx_l
                break
        df_csv = pd.read_csv(io.StringIO(texto_csv), sep=sep_csv, skiprows=skip_rows, decimal=",")
        df_csv.columns = [str(c).strip().upper() for c in df_csv.columns]

        col_tk = next((c for c in df_csv.columns if any(k in c for k in ("TICKER", "CODIGO", "INSTRUMENTO", "PAPEL", "SERIE"))), None)
        col_st = next((c for c in df_csv.columns if any(k in c for k in ("STRIKE", "EXERCICIO"))), None)
        col_tp = next((c for c in df_csv.columns if any(k in c for k in ("TIPO", "OPCAO", "SIDE"))), "")
        col_oi = next((c for c in df_csv.columns if any(k in c for k in ("ABERTO", "OPEN", "CONTRATOS", "QUANTIDADE", "VOLUME", "OI"))), None)
        col_pr = next((c for c in df_csv.columns if any(k in c for k in ("FECHAMENTO", "ULTIMO", "PREMIO", "AJUSTE", "PRECO"))), None)
        col_vc = next((c for c in df_csv.columns if any(k in c for k in ("VENCIMENTO", "EXPIRACAO", "DATA_VENC"))), None)

        if col_tk and col_st:
            for _, row in df_csv.iterrows():
                tk = str(row[col_tk]).strip().upper()
                pref = tk[:4]
                if pref not in mapa_prefixo:
                    continue
                try:
                    strike = float(str(row[col_st]).replace(".", "").replace(",", ".")) if "," in str(row[col_st]) else float(row[col_st])
                except Exception:
                    continue
                vol = 10
                if col_oi and pd.notna(row[col_oi]):
                    try:
                        vol = int(float(str(row[col_oi]).replace(".", "").replace(",", ".")))
                    except Exception:
                        vol = 10
                premio = 0.5
                if col_pr and pd.notna(row[col_pr]):
                    try:
                        premio = max(float(str(row[col_pr]).replace(".", "").replace(",", ".")), 0.01)
                    except Exception:
                        premio = 0.5
                venc_dt = hoje + pd.Timedelta(days=15)
                if col_vc and pd.notna(row[col_vc]):
                    try:
                        venc_dt = pd.to_datetime(str(row[col_vc]).strip(), dayfirst=True)
                    except Exception:
                        pass
                registros.append({
                    "Ativo": mapa_prefixo[pref], "Tipo": inferir_tipo_b3(tk, row[col_tp] if col_tp else ""),
                    "Strike": strike, "Vencimento": venc_dt,
                    "Premio_Fech": premio, "OI_Abs": max(vol, 1), "Volume_Dia": vol
                })
        fonte_label = f"B3 Oficial CSV ({data_arq})"

    elif nome_arq.endswith(".PDF"):
        reader = PdfReader(io.BytesIO(arquivo_up.read()))
        texto_pdf = "\n".join(page.extract_text() or "" for page in reader.pages)
        padrao_opt = re.compile(r"\b([A-Z]{4}[A-X]\d{1,3})\b[^\n]*?(\d{1,4}[.,]\d{2})[^\n]*?(\d[\d.]*)")
        for match in padrao_opt.finditer(texto_pdf.upper()):
            tk = match.group(1)
            pref = tk[:4]
            if pref not in mapa_prefixo:
                continue
            try:
                strike = float(match.group(2).replace(".", "").replace(",", ".")) if "," in match.group(2) else float(match.group(2))
                vol = int(match.group(3).replace(".", ""))
            except Exception:
                continue
            registros.append({
                "Ativo": mapa_prefixo[pref], "Tipo": inferir_tipo_b3(tk),
                "Strike": strike, "Vencimento": hoje + pd.Timedelta(days=15),
                "Premio_Fech": 0.5, "OI_Abs": max(vol, 1), "Volume_Dia": vol
            })
        fonte_label = f"B3 Boletim PDF ({data_arq})"
    else:
        fonte_label = "B3"

    saida = list()
    for r in registros:
        ativo = r["Ativo"]
        spot_f = spots_fech.get(ativo, spots_live.get(ativo, 0))
        spot_a = spots_live.get(ativo, spot_f)
        if spot_f <= 0 or spot_a <= 0:
            continue
        dte = max(int(np.busday_count(hoje.date(), r["Vencimento"].date())), 1)
        T = dte / 252.0
        horizonte = "Curto Prazo (0-5 DTE)" if dte <= 5 else ("Semanal / Mensal (6-25 DTE)" if dte <= 25 else "Longo Prazo (>25 DTE)")
        dist_pct = ((r["Strike"] / spot_a) - 1.0) * 100.0
        if abs(dist_pct) > 8.5:
            continue
        faixa = round(dist_pct * 2) / 2
        iv, delta, gamma, vanna = calcular_gregas_completas(r["Premio_Fech"], spot_f, r["Strike"], T, taxa_selic, r["Tipo"], ATIVOS_CONFIG[ativo]["iv_base"])
        oi = r["OI_Abs"]
        vol_dia = r["Volume_Dia"]
        sinal = 1 if r["Tipo"] == "Call" else -1
        fator_g = gamma * (spot_a ** 2) * 0.01 / 1e6
        fator_d = delta * spot_a / 1e6
        fator_v = vanna * spot_a * 0.01 / 1e6
        saida.append({
            "Ativo": ativo, "Spot": spot_a, "Tipo": r["Tipo"], "DTE": dte, "Horizonte": horizonte,
            "Faixa_Spot_%": faixa, "OI": oi, "Vol": vol_dia, "IV_%": iv * 100.0,
            "DEX_OI": oi * fator_d, "DEX_Vol": vol_dia * fator_d,
            "GEX_OI": sinal * oi * fator_g, "GEX_Vol": sinal * vol_dia * fator_g,
            "Vanna_OI": oi * fator_v, "Vanna_Vol": vol_dia * fator_v
        })
    return pd.DataFrame(saida), ifnc_auto, fonte_label

def carregar_dados(taxa_selic, arquivo_upload=None):
    spots_live, ifnc_auto = buscar_cotacoes()
    if arquivo_upload is not None:
        df_up, idx_up, txt_up = processar_arquivo_b3_ifnc(arquivo_upload, spots_live, ifnc_auto, taxa_selic)
        if not df_up.empty:
            return df_up, idx_up, txt_up

    np.random.seed(42)
    registros = list()
    for ativo, cfg in ATIVOS_CONFIG.items():
        spot_atual = spots_live[ativo]
        for dte in (3, 12, 22, 45):
            T = dte / 252.0
            horizonte = "Curto Prazo (0-5 DTE)" if dte <= 5 else ("Semanal / Mensal (6-25 DTE)" if dte <= 25 else "Longo Prazo (>25 DTE)")
            for m in np.arange(-0.08, 0.085, 0.005):
                strike = round(spot_atual * (1 + m), 2)
                faixa = round(m * 200) / 2
                iv = np.clip(cfg["iv_base"] - 0.35 * m + 0.8 * (m ** 2), 0.12, 0.80)
                liq = np.exp(-20 * (m ** 2)) * (120000 / spot_atual) * cfg["peso"] * 5
                for tipo, mult in (("Call", 1.2 if m >= 0 else 0.6), ("Put", 1.3 if m <= 0 else 0.5)):
                    oi = max(int(np.random.poisson(liq * mult)), 5)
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
st.sidebar.header("⚙️ Filtros IFNC")
horizontes = st.sidebar.multiselect("Vencimentos:", ("Curto Prazo (0-5 DTE)", "Semanal / Mensal (6-25 DTE)", "Longo Prazo (>25 DTE)"), default=("Curto Prazo (0-5 DTE)", "Semanal / Mensal (6-25 DTE)"))
ativos = st.sidebar.multiselect("Cesta IFNC:", list(ATIVOS_CONFIG.keys()), default=list(ATIVOS_CONFIG.keys()))
selic = st.sidebar.slider("Selic (% a.a.):", 8.0, 16.0, 12.25, 0.25) / 100.0
if st.sidebar.button("Atualizar Cotacoes"):
    st.cache_data.clear()

with st.expander("📂 Subir Arquivo Oficial da B3 (.ZIP COTAHIST, .CSV ou .PDF Boletim) — Bancos IFNC", expanded=False):
    arq_b3_zip = st.file_uploader("Selecione o .ZIP (COTAHIST), .CSV ou .PDF (Boletim B3):", type=["zip", "csv", "pdf"], key="up_b3_ifnc_topo")

df_raw, ifnc_auto, fonte_txt = carregar_dados(selic, arq_b3_zip)

top1, top2, top3 = st.columns((1.1, 1.1, 2.2))
with top1:
    ifnc_input = st.number_input("Cotacao Atual IFNC (Pts)", min_value=5000.0, max_value=50000.0, value=float(round(ifnc_auto, 0)), step=50.0)
ifnc_ref = ifnc_input

df_raw["Faixa_Limpa_%"] = df_raw["Faixa_Spot_%"].round(0)
df_raw["Pontos_IFNC"] = (ifnc_ref * (1 + df_raw["Faixa_Limpa_%"] / 100.0)).round(0).astype(int)
df = df_raw[(df_raw["Horizonte"].isin(horizontes)) & (df_raw["Ativo"].isin(ativos)) & (df_raw["Faixa_Limpa_%"].between(-8.0, 8.0))]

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
        <div class="kpi-title">NIVEIS INSTITUCIONAIS IFNC (±8% • SETOR FINANCEIRO)</div>
        <div style="font-size:1.10rem; font-weight:700; color:#F8FAFC; margin-top:8px;">
            Gamma Flip: <span style="color:#00E5FF;">{gf_pts:,} pts</span> &nbsp;|&nbsp;
            Call Wall: <span style="color:#00E676;">{cw_pts:,} pts</span> &nbsp;|&nbsp;
            Put Wall: <span style="color:#FF9100;">{pw_pts:,} pts</span>
        </div>
    </div>
    """.replace(",", "."), unsafe_allow_html=True)

st.write("")

r1, r2, r3 = st.columns(3)
with r1:
    regime_g = "MM LONGO (Estabiliza)" if net_gex >= 0 else "MM CURTO (Acelera)"
    pill_g = "kpi-pill-green" if net_gex >= 0 else "kpi-pill-red"
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">MM (GAMA IFNC)</div>
        <div class="kpi-main">{regime_g}</div>
        <span class="kpi-pill {pill_g}">GEX liquido: R$ {net_gex:,.1f} M</span>
    </div>
    """, unsafe_allow_html=True)

with r2:
    regime_d = "ALTISTA (Compra)" if net_dex >= 0 else "BAIXISTA (Venda)"
    pill_d = "kpi-pill-green" if net_dex >= 0 else "kpi-pill-red"
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">FLUXO (DELTA IFNC)</div>
        <div class="kpi-main">{regime_d}</div>
        <span class="kpi-pill {pill_d}">DEX liquido: R$ {net_dex:,.1f} M</span>
    </div>
    """, unsafe_allow_html=True)

with r3:
    gex_ativo = df.groupby("Ativo")["GEX_OI"].sum()
    banco_lider = gex_ativo.abs().idxmax()
    val_banco = gex_ativo[banco_lider]
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">BANCO DOMINANTE DO DIA</div>
        <div class="kpi-main">{banco_lider}</div>
        <span class="kpi-pill">GEX Ativo: R$ {val_banco:+,.1f} M</span>
    </div>
    """, unsafe_allow_html=True)
st.markdown("### 🎯 ESTRUTURA GAMA & RISCO + MAPA DE PRESSAO TRIPLA (IFNC ±8%)")

y_vals = [f"{p:,}".replace(",", ".") for p in grp.index]
spot_idx = int(np.abs(grp.index - ifnc_ref).argmin())
spot_txt = f"IFNC: {int(ifnc_ref):,}".replace(",", ".")

def fmt_val_ifnc(v):
    return f"{v:+.2f}M".replace(".", ",") if abs(v) >= 0.1 else f"{v*1000:+.0f}K"

def montar_anotacoes_ifnc(col_vol, col_oi, max_eixo):
    anotacoes = []
    for idx_y, (vv, vo) in enumerate(zip(grp[col_vol], grp[col_oi])):
        ponta = vv if abs(vv) >= abs(vo) else vo
        lado_pos = ponta >= 0
        texto = f"<b>{fmt_val_ifnc(vv)} <span style='color:#CBD5E1;'>({fmt_val_ifnc(vo)})</span></b>"
        offset_x = ponta + (max_eixo * 0.035) if lado_pos else ponta - (max_eixo * 0.035)
        anotacoes.append(dict(
            x=offset_x, y=idx_y, text=texto,
            xanchor="left" if lado_pos else "right",
            yanchor="middle", showarrow=False,
            font=dict(size=12, color="#FFFFFF")
        ))
    return anotacoes

max_d = max(grp["DEX_OI"].abs().max(), grp["DEX_Vol"].abs().max(), 0.5) * 2.45
max_g = max(grp["GEX_OI"].abs().max(), grp["GEX_Vol"].abs().max(), 0.1) * 2.45
max_v = max(grp["Vanna_OI"].abs().max(), grp["Vanna_Vol"].abs().max(), 0.05) * 2.50

layout_triplo = dict(
    paper_bgcolor="#090C10", plot_bgcolor="#0D1117",
    font=dict(color="#F8FAFC", size=12),
    barmode="overlay", showlegend=False, height=640,
    yaxis=dict(gridcolor="#1C2128", type="category", tickfont=dict(size=11, color="#FFFFFF")),
    margin=dict(l=72, r=20, t=45, b=25)
)

col_d, col_g, col_v = st.columns(3)

with col_d:
    fig_d = go.Figure()
    fig_d.add_trace(go.Bar(y=y_vals, x=grp["DEX_OI"], orientation="h", marker_color=["rgba(0, 230, 118, 0.25)" if v >= 0 else "rgba(255, 145, 0, 0.25)" for v in grp["DEX_OI"]]))
    fig_d.add_trace(go.Bar(y=y_vals, x=grp["DEX_Vol"], orientation="h", marker_color=["#00E676" if v >= 0 else "#FF9100" for v in grp["DEX_Vol"]], width=0.45))
    fig_d.add_hline(y=spot_idx, line_dash="dash", line_color="#00E5FF", line_width=2, annotation_text=spot_txt, annotation_position="top left", annotation_font=dict(color="#00E5FF", size=11))
    fig_d.update_layout(title=dict(text="DELTA FLOW (DEX) • Hoje (Acum.)", font=dict(size=14, color="#FFFFFF")), xaxis=dict(range=[-max_d, max_d], gridcolor="#1C2128", zerolinecolor="#475569"), annotations=montar_anotacoes_ifnc("DEX_Vol", "DEX_OI", max_d), **layout_triplo)
    st.plotly_chart(fig_d, use_container_width=True)

with col_g:
    fig_g = go.Figure()
    fig_g.add_trace(go.Bar(y=y_vals, x=grp["GEX_OI"], orientation="h", marker_color=["rgba(170, 0, 255, 0.28)" if v >= 0 else "rgba(255, 145, 0, 0.28)" for v in grp["GEX_OI"]]))
    fig_g.add_trace(go.Bar(y=y_vals, x=grp["GEX_Vol"], orientation="h", marker_color=["#AA00FF" if v >= 0 else "#FF9100" for v in grp["GEX_Vol"]], width=0.45))
    fig_g.add_hline(y=spot_idx, line_dash="dash", line_color="#00E5FF", line_width=2, annotation_text=spot_txt, annotation_position="top left", annotation_font=dict(color="#00E5FF", size=11))
    fig_g.update_layout(title=dict(text="EXPOSICAO GAMA (GEX) • Hoje (Acum.)", font=dict(size=14, color="#FFFFFF")), xaxis=dict(range=[-max_g, max_g], gridcolor="#1C2128", zerolinecolor="#475569"), annotations=montar_anotacoes_ifnc("GEX_Vol", "GEX_OI", max_g), **layout_triplo)
    st.plotly_chart(fig_g, use_container_width=True)

with col_v:
    fig_v = go.Figure()
    fig_v.add_trace(go.Bar(y=y_vals, x=grp["Vanna_OI"], orientation="h", marker_color=["rgba(0, 230, 118, 0.25)" if v >= 0 else "rgba(255, 23, 68, 0.25)" for v in grp["Vanna_OI"]]))
    fig_v.add_trace(go.Bar(y=y_vals, x=grp["Vanna_Vol"], orientation="h", marker_color=["#00E676" if v >= 0 else "#FF1744" for v in grp["Vanna_Vol"]], width=0.45))
    fig_v.add_hline(y=spot_idx, line_dash="dash", line_color="#00E5FF", line_width=2, annotation_text=spot_txt, annotation_position="top left", annotation_font=dict(color="#00E5FF", size=11))
    fig_v.update_layout(title=dict(text="VANNA (dDelta/dVol) • Hoje (Acum.)", font=dict(size=14, color="#FFFFFF")), xaxis=dict(range=[-max_v, max_v], gridcolor="#1C2128", zerolinecolor="#475569"), annotations=montar_anotacoes_ifnc("Vanna_Vol", "Vanna_OI", max_v), **layout_triplo)
    st.plotly_chart(fig_v, use_container_width=True)

l1, l2, l3 = st.columns(3)
with l1:
    st.markdown("""<div style="background-color:#11161D; border:1px solid #00E676; border-radius:8px; padding:12px; font-size:0.82rem; height:100%;">
    <b style="color:#00E676;">▲ DELTA FLOW (DEX) — Direcao do Hedge</b><br>
    • <b>1º Numero (Branco) & Barra Clara:</b> <b>Fluxo de Hoje (Vol)</b>.<br>
    • <b>2º Numero (Parenteses) & Barra Escura:</b> <b>Acumulado (OI)</b>.<br>
    • <b>Verde (+ Direita):</b> Compra de bancos. <b>Laranja (- Esquerda):</b> Venda.
    </div>""", unsafe_allow_html=True)
with l2:
    st.markdown("""<div style="background-color:#11161D; border:1px solid #AA00FF; border-radius:8px; padding:12px; font-size:0.82rem; height:100%;">
    <b style="color:#D500F9;">● EXPOSICAO GAMA (GEX) — Volatilidade</b><br>
    • <b>Formato na ponta:</b> <b>Hoje (Acumulado)</b> fora das barras.<br>
    • <b>Roxo (+ Direita):</b> <i>Long Gamma</i> (dealers travam o setor financeiro).<br>
    • <b>Laranja (- Esquerda):</b> <i>Short Gamma</i> (dealers aceleram rompimentos).
    </div>""", unsafe_allow_html=True)
with l3:
    st.markdown("""<div style="background-color:#11161D; border:1px solid #FFD600; border-radius:8px; padding:12px; font-size:0.82rem; height:100%;">
    <b style="color:#FFD600;">⚡ VANNA — Efeito da Volatilidade (IV)</b><br>
    • <b>Formato na ponta:</b> <b>Hoje (Acumulado)</b> fora das barras.<br>
    • <b>Verde (+ Direita):</b> Queda da IV gera recompra de bancos (alta).<br>
    • <b>Vermelho (- Esquerda):</b> Alta da IV gera venda de bancos (queda).
    </div>""", unsafe_allow_html=True)
st.write("")
st.markdown("### 🏦 MATRIZ ACUMULADA POR NIVEL DO IFNC (±8% DO FECHAMENTO)")

df_niv = df.copy()
df_niv["Strike_Exato_R$"] = (df_niv["Spot"] * (1 + df_niv["Faixa_Spot_%"] / 100.0)).round(2)
df_niv["Pontos_IFNC_Exato"] = ifnc_ref * (df_niv["Strike_Exato_R$"] / df_niv["Spot"])
df_niv["Nivel_IFNC"] = (df_niv["Pontos_IFNC_Exato"] / 50.0).round(0).astype(int) * 50
df_niv = df_niv[df_niv["Nivel_IFNC"].between(ifnc_ref * 0.92, ifnc_ref * 1.08)]

linhas_acum = list()
for nivel_pts in sorted(df_niv["Nivel_IFNC"].unique(), reverse=True):
    sub_n = df_niv[df_niv["Nivel_IFNC"] == nivel_pts]
    sub_c = sub_n[sub_n["Tipo"] == "Call"]
    sub_p = sub_n[sub_n["Tipo"] == "Put"]

    oi_c, oi_p = int(sub_c["OI"].sum()), int(sub_p["OI"].sum())
    vol_c, vol_p = int(sub_c["Vol"].sum()), int(sub_p["Vol"].sum())
    net_g, net_d = float(sub_n["GEX_OI"].sum()), float(sub_n["DEX_OI"].sum())

    top_3_bancos = (
        sub_n.assign(Forca=sub_n["GEX_OI"].abs() + sub_n["DEX_OI"].abs())
        .groupby("Ativo")["Forca"].sum()
        .nlargest(3).index.tolist()
    )
    lideres_str = ", ".join(top_3_bancos)

    oi_tot = max(oi_c + oi_p, 1)
    vol_tot = vol_c + vol_p
    ratio_vo = vol_tot / oi_tot
    dist_pct = abs((nivel_pts / ifnc_ref) - 1.0) * 100.0

    if ratio_vo > 0.95 and dist_pct <= 2.0 and vol_c > vol_p:
        status_n = "🟢 Abertura Call (Alta)"
    elif ratio_vo > 0.95 and dist_pct <= 2.0 and vol_p >= vol_c:
        status_n = "🔴 Abertura Put (Baixa)"
    elif ratio_vo <= 0.45:
        status_n = "🔵 Muro Passivo (Defesa)"
    else:
        status_n = "🟡 Realizacao / Giro"

    linhas_acum.append({
        "Nivel_IFNC": int(nivel_pts),
        "Status_Fluxo": status_n,
        "OI_Call": oi_c, "OI_Put": oi_p, "Vol_Call": vol_c, "Vol_Put": vol_p,
        "Net_GEX": net_g, "Net_DEX": net_d, "Bancos_Dominantes": lideres_str
    })

df_tabela_acum = pd.DataFrame(linhas_acum)
if not df_tabela_acum.empty:
    df_tabela_acum["GEX_Acumulado"] = df_tabela_acum["Net_GEX"].cumsum()
    st.dataframe(
        df_tabela_acum[[
            "Nivel_IFNC", "Status_Fluxo", "OI_Call", "OI_Put",
            "Vol_Call", "Vol_Put", "Net_GEX", "GEX_Acumulado", "Net_DEX", "Bancos_Dominantes"
        ]].style.format({
            "Nivel_IFNC": "{:,.0f} pts", "OI_Call": "{:,.0f}", "OI_Put": "{:,.0f}",
            "Vol_Call": "{:,.0f}", "Vol_Put": "{:,.0f}",
            "Net_GEX": "R$ {:+.2f} M", "GEX_Acumulado": "R$ {:+.2f} M", "Net_DEX": "R$ {:+.2f} M"
        }),
        use_container_width=True, hide_index=True, height=440
    )

st.markdown(f"""
<div style="background-color:#11161D; border:1px solid #232A34; border-radius:8px; padding:14px 18px; margin-top:10px; font-size:0.84rem; line-height:1.55;">
<b style="color:#00E5FF; font-size:0.95rem;">📖 O QUE ACONTECE QUANDO O IFNC CHEGA EM CADA REGIAO DA TABELA ACIMA:</b><br><br>
<table style="width:100%; border-collapse:collapse; color:#E2E8F0;">
  <tr style="border-bottom:1px solid #232A34; text-align:left; color:#8B949E;">
    <th style="padding:7px; width:24%;">Regiao / Status na Tabela</th>
    <th style="padding:7px; width:40%;">O que Acontece nos Bastidores (Bancos/Dealers)</th>
    <th style="padding:7px; width:36%;">Possivel Acao ao Tocar o Nivel</th>
  </tr>
  <tr style="border-bottom:1px solid #1C2128;">
    <td style="padding:7px;"><b>🔵 Muro Passivo (Defesa)</b><br><span style="color:#58A6FF; font-size:0.78rem;">OI muito alto + Volume baixo</span></td>
    <td style="padding:7px;">Grande estoque de opcoes antigas sem giro novo. Os <i>Market Makers</i> defendem a faixa vendendo na resistencia e comprando no suporte.</td>
    <td style="padding:7px;"><b>Rejeicao / Volta ao Meio:</b> Alta chance de segurar os bancos e devolver o movimento. Bom ponto para <b>operacoes de reversao</b>.</td>
  </tr>
  <tr style="border-bottom:1px solid #1C2128;">
    <td style="padding:7px;"><b>🟢 Abertura Call (Alta)</b><br><span style="color:#3FB950; font-size:0.78rem;">Volume novo forte na compra</span></td>
    <td style="padding:7px;">Players entrando agora apostando na alta dos bancos. Os dealers precisam comprar acoes financeiras para cobrir o risco (<i>Delta Hedge</i>).</td>
    <td style="padding:7px;"><b>Rompimento e Impulso:</b> Se superar o nivel com candle forte, tende a acelerar rumo ao <b>Call Wall ({cw_pts:,} pts)</b>.</td>
  </tr>
  <tr style="border-bottom:1px solid #1C2128;">
    <td style="padding:7px;"><b>🔴 Abertura Put (Baixa)</b><br><span style="color:#F85149; font-size:0.78rem;">Volume novo forte na venda</span></td>
    <td style="padding:7px;">Fundos montando protecao ou aposta na queda. Os dealers vendem acoes do setor financeiro, puxando o WIN junto para baixo.</td>
    <td style="padding:7px;"><b>Aceleracao Vendedora:</b> Perder o suporte com fluxo vendedor abre espaco rapido ate o <b>Put Wall ({pw_pts:,} pts)</b>.</td>
  </tr>
  <tr>
    <td style="padding:7px;"><b>🟡 Realizacao / Giro</b><br><span style="color:#FFD600; font-size:0.78rem;">Niveis extremos (&gt; 2% do Spot)</span></td>
    <td style="padding:7px;">Quem comprou opcoes antes esta encerrando no alvo para embolsar lucro, fazendo os bancos desmontarem o hedge contrario.</td>
    <td style="padding:7px;"><b>Exaustao no Alvo:</b> Ponto ideal para <b>realizar parciais</b> e aguardar confirmacao antes de novas entradas.</td>
  </tr>
</table>
</div>
""".replace(",", "."), unsafe_allow_html=True)
st.write("")
st.markdown("### 📟 GERADOR PROFIT PRO — IFNC (±8% DO FECHAMENTO)")
st.caption("Traz toda a grade de ±8% ja com o parametro 'Abertura_Pregao(0)' editavel direto no grafico do Profit.")

df_tmp = df_raw[df_raw["Ativo"].isin(ativos)].copy()
df_tmp["Strike_R$"] = (df_tmp["Spot"] * (1 + df_tmp["Faixa_Spot_%"] / 100.0)).round(2)
df_tmp["Nivel_Real"] = (ifnc_ref * (df_tmp["Strike_R$"] / df_tmp["Spot"])).round(0).astype(int)
df_tmp = df_tmp[df_tmp["Nivel_Real"].between(ifnc_ref * 0.92, ifnc_ref * 1.08)]
df_tmp["Vol_Pos"] = np.where(df_tmp["Tipo"] == "Call", df_tmp["Vol"], 0)
df_tmp["Vol_Neg"] = np.where(df_tmp["Tipo"] == "Put", -df_tmp["Vol"], 0)

df_exp = df_tmp.groupby("Nivel_Real").agg(DEX_OI=("DEX_OI", "sum"), GEX_OI=("GEX_OI", "sum"), Vol_Pos=("Vol_Pos", "sum"), Vol_Neg=("Vol_Neg", "sum")).reset_index().sort_values("Nivel_Real")
df_exp["Forca"] = df_exp["GEX_OI"].abs() * 10 + df_exp["DEX_OI"].abs() + (df_exp["Vol_Pos"] + df_exp["Vol_Neg"].abs()) / 100000.0

def filtrar_sem_sobrep(df_sub, min_dist=70):
    sel, ult = [], None
    for _, r in df_sub.iterrows():
        nv = int(r["Nivel_Real"])
        if ult is None or abs(nv - ult) >= min_dist:
            sel.append(r)
            ult = nv
    return pd.DataFrame(sel)

spot_int = int(round(ifnc_ref))
acima_all = filtrar_sem_sobrep(df_exp[df_exp["Nivel_Real"] > spot_int].sort_values(["Nivel_Real", "Forca"], ascending=[True, False]), min_dist=70)
abaixo_all = filtrar_sem_sobrep(df_exp[df_exp["Nivel_Real"] < spot_int].sort_values(["Nivel_Real", "Forca"], ascending=[False, False]), min_dist=70)
grade_8 = pd.concat([acima_all, abaixo_all]).sort_values("Nivel_Real", ascending=False)
max_f = max(grade_8["Forca"].max(), 0.001) if not grade_8.empty else 1.0

linhas_ntsl = ""
for _, rp in grade_8.iterrows():
    nv = int(rp["Nivel_Real"])
    gv, dv = float(rp["GEX_OI"]), float(rp["DEX_OI"])
    vpk, vnk = int(round(rp["Vol_Pos"] / 1000.0)), int(round(abs(rp["Vol_Neg"]) / 1000.0))
    esp = int(np.clip(round((rp["Forca"] / max_f) * 4), 1, 4))
    est = 0 if esp >= 3 else 1
    g_txt, d_txt = formatar_valor_fin(gv), formatar_valor_fin(dv)

    if abs(nv - cw_pts) <= 45:
        tag, cor = "CALL WALL", "clLime"
    elif abs(nv - pw_pts) <= 45:
        tag, cor = "PUT WALL", "clRed"
    elif abs(nv - gf_pts) <= 45:
        tag, cor = "GAMMA FLIP", "clAqua"
    elif gv >= 0:
        tag, cor = "LONG GEX (+)", "clFuchsia"
    else:
        tag, cor = "SHORT GEX (-)", "clYellow"

    rot = f"{tag} | GEX: {g_txt} | DEX: {d_txt} | Vol: +{vpk}k / -{vnk}k"
    linhas_ntsl += f'    HorizontalLineCustom(Round(({nv}.0 * Fator) / 5) * 5, {cor}, {esp}, {est}, "{rot}", 8, tpTopRight, 0, 0, 0, 900, 1900);\n'

codigo_ifnc_ntsl = f"""// =========================================================================
// TERMINAL GAMMA IFNC - GRADE ±8% + CALIBRACAO ABERTURA (PROFIT PRO)
// =========================================================================
input
  Abertura_Pregao(0); // Digite a abertura do IFNC ou deixe 0 para manter base

var
  linesDrawn : boolean;
  Fator, SpotPlot : float;

begin
  if (Abertura_Pregao > 0) then
    Fator := Abertura_Pregao / {spot_int}.0
  else
    Fator := 1.0;

  SpotPlot := Round(({spot_int}.0 * Fator) / 5) * 5;
  Plot(SpotPlot);
  SetPlotColor(1, clAqua);
  SetPlotWidth(1, 2);

  if (not linesDrawn) then
  begin
{linhas_ntsl}    linesDrawn := true;
  end;
end;"""

st.download_button("📥 Baixar Indicador IFNC ±8% (.txt)", codigo_ifnc_ntsl, "Indicador_IFNC_8pct_Profit.txt", "text/plain", key="dl_ifnc")
st.code(codigo_ifnc_ntsl, language="text")

st.write("")
st.markdown("### 🧪 GERADOR DE TESTE • IFNC (±8%) + AGRESSÃO EDITÁVEL (1 MINUTO)")
st.caption("Indicador separado para testes: Amarelo (20k–29.999) • Ciano (30k–39.999) • Fúcsia (40k+) com níveis editáveis nos parâmetros do Profit.")

cab_ifnc_novo = """input
  Abertura_Pregao(0);       // Digite a abertura do IFNC ou deixe 0
  Agressao_Nivel_1(20000);  // Amarelo: de Nivel 1 ate Nivel 2 - 1
  Agressao_Nivel_2(30000);  // Ciano:   de Nivel 2 ate Nivel 3 - 1
  Agressao_Nivel_3(40000);  // Fuscia:  a partir de Nivel 3 em diante

var
  linesDrawn : boolean;
  Fator, SpotPlot, AccSaldo, SaldoCandle, AbsSaldo : float;"""

bloco_agr_ifnc = """
  // Detector de Agressao Liquida no Candle (1 Minuto)
  AccSaldo    := AccAgressSaldo(1);
  SaldoCandle := AccSaldo - AccSaldo[1];
  AbsSaldo    := Abs(SaldoCandle);

  if (AbsSaldo >= Agressao_Nivel_3) then
    PaintBar(clFuchsia)
  else if (AbsSaldo >= Agressao_Nivel_2) then
    PaintBar(clAqua)
  else if (AbsSaldo >= Agressao_Nivel_1) then
    PaintBar(clYellow);

  if (SaldoCandle >= Agressao_Nivel_1) then
  begin
    Plot2(Low - (2 * MinPriceIncrement));
    SetPlotColor(2, clLime);
    SetPlotWidth(2, 3);
  end
  else if (SaldoCandle <= -Agressao_Nivel_1) then
  begin
    Plot3(High + (2 * MinPriceIncrement));
    SetPlotColor(3, clRed);
    SetPlotWidth(3, 3);
  end;
end;"""

cod_teste_ifnc = codigo_ifnc_ntsl.replace("""input
  Abertura_Pregao(0); // Digite a abertura do IFNC ou deixe 0 para manter base

var
  linesDrawn : boolean;
  Fator, SpotPlot : float;""", cab_ifnc_novo)[:-4] + bloco_agr_ifnc

st.download_button("📥 Baixar Teste IFNC + Agressão (.txt)", cod_teste_ifnc, "Teste_IFNC_Agressao_Profit.txt", "text/plain", key="dl_t_ifnc")
st.code(cod_teste_ifnc, language="text")
