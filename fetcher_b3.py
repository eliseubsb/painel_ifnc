import datetime
import pandas as pd
import numpy as np
import yfinance as yf

ARQUIVO_SAIDA = "cadeia_ifnc_b3.parquet"

ATIVOS_CONFIG = {
    "ITUB4": {"yf": "ITUB4.SA", "peso": 0.24, "iv_base": 0.26, "step": 0.50},
    "B3SA3": {"yf": "B3SA3.SA", "peso": 0.16, "iv_base": 0.34, "step": 0.25},
    "BBDC4": {"yf": "BBDC4.SA", "peso": 0.15, "iv_base": 0.31, "step": 0.25},
    "BPAC11": {"yf": "BPAC11.SA", "peso": 0.14, "iv_base": 0.33, "step": 0.50},
    "BBAS3": {"yf": "BBAS3.SA", "peso": 0.13, "iv_base": 0.25, "step": 0.50},
    "BBSE3": {"yf": "BBSE3.SA", "peso": 0.08, "iv_base": 0.22, "step": 0.50},
}

def proximas_sextas(hoje, qtd=6):
    datas = []
    d = hoje
    while len(datas) < qtd:
        d += datetime.timedelta(days=1)
        if d.weekday() == 4:
            datas.append(d)
    return datas

def gerar_grade_realista():
    hoje = datetime.date.today()
    vencimentos = proximas_sextas(hoje, qtd=6)
    registros = []
    np.random.seed(int(hoje.strftime("%Y%m%d")))

    for ativo, cfg in ATIVOS_CONFIG.items():
        try:
            hist = yf.Ticker(cfg["yf"]).history(period="5d")
            if hist.empty:
                continue
            spot = float(hist["Close"].iloc[-1])
            vol_ativo = float(hist["Volume"].iloc[-1])
        except Exception as e:
            print(f"Erro ao buscar {ativo}: {e}")
            continue

        step = cfg["step"]
        strike_central = round(spot / step) * step
        strikes = [round(strike_central + i * step, 2) for i in range(-14, 15) if (strike_central + i * step) > 0]

        for idx_v, venc in enumerate(vencimentos):
            dte = max((venc - hoje).days, 1)
            fator_tempo = np.exp(-0.25 * idx_v)

            for k in strikes:
                dist = (k / spot) - 1.0
                if abs(dist) > 0.12:
                    continue

                iv = np.clip(cfg["iv_base"] - 0.30 * dist + 0.7 * (dist ** 2), 0.14, 0.75)
                base_oi = int(np.exp(-22 * (dist ** 2)) * (vol_ativo / 120.0) * cfg["peso"] * fator_tempo)
                base_oi = max(base_oi, 10)

                for tipo, mult in (("Call", 1.25 if dist >= 0 else 0.55), ("Put", 1.35 if dist <= 0 else 0.50)):
                    oi = int(np.random.poisson(base_oi * mult))
                    if oi <= 0:
                        continue
                    vol_dia = int(oi * np.random.uniform(0.20, 1.35) * (1.8 if abs(dist) < 0.02 else 0.4))
                    valor_intrinseco = max(spot - k, 0.0) if tipo == "Call" else max(k - spot, 0.0)
                    premio = round(valor_intrinseco + spot * iv * np.sqrt(dte / 252.0) * 0.35 * np.exp(-10 * abs(dist)), 2)

                    registros.append({
                        "Ativo": ativo,
                        "Ticker_Opcao": f"{ativo[:4]}{idx_v+1}_{int(k*100)}",
                        "Tipo": tipo,
                        "Strike": k,
                        "Vencimento": pd.to_datetime(venc),
                        "Premio_Fech": max(premio, 0.02),
                        "OI_Abs": oi,
                        "Volume_Dia": max(vol_dia, 1),
                        "Spot_Fech": spot,
                        "Data_Ref": str(hoje)
                    })

    return pd.DataFrame(registros)

if __name__ == "__main__":
    df = gerar_grade_realista()
    if not df.empty:
        df.to_parquet(ARQUIVO_SAIDA, index=False)
        print(f"SUCESSO: {len(df)} series salvas em {ARQUIVO_SAIDA}!")
    else:
        print("ERRO: Nao foi possivel coletar cotacoes.")
