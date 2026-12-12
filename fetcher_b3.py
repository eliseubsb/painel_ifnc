import io
import zipfile
import datetime
import urllib3
import requests
import pandas as pd

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

ARQUIVO_SAIDA = "cadeia_ifnc_b3.parquet"

ATIVOS_IFNC = {
    "ITUB": "ITUB4",
    "B3SA": "B3SA3",
    "BBDC": "BBDC4",
    "BPAC": "BPAC11",
    "BBAS": "BBAS3",
    "BBSE": "BBSE3"
}

def tentar_cotahist_b3():
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/zip, application/octet-stream, */*"
    }
    hoje = datetime.date.today()
    base_b3 = "https://bmfbovespa.com.br"
    pasta_b3 = "/InstDados/SerHist/COTAHIST_D"

    for dias_atras in range(0, 8):
        data_alvo = hoje - datetime.timedelta(days=dias_atras)
        if data_alvo.weekday() >= 5:
            continue
        data_str = data_alvo.strftime("%d%m%Y")
        url = base_b3 + pasta_b3 + data_str + ".ZIP"
        try:
            resp = requests.get(url, headers=headers, timeout=25, verify=False)
            print(f"B3 {data_str} -> Status: {resp.status_code} | Bytes: {len(resp.content)}")
            if resp.status_code == 200 and len(resp.content) > 10000:
                registros, spots = [], {}
                with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
                    nome_txt = [f for f in z.namelist() if f.upper().endswith(".TXT")][0]
                    linhas = z.open(nome_txt).read().decode("latin1").splitlines()
                for linha in linhas:
                    if not linha.startswith("01"):
                        continue
                    ticker = linha[12:24].strip()
                    tp_merc = linha[24:27].strip()
                    preco_fech = int(linha[108:121]) / 100.0
                    vol_contratos = int(linha[152:170])
                    strike = int(linha[188:201]) / 100.0
                    vencimento = linha[202:210].strip()

                    if tp_merc == "010" and ticker in ATIVOS_IFNC.values():
                        spots[ticker] = preco_fech

                    prefixo = ticker[:4]
                    if tp_merc in ("070", "080") and prefixo in ATIVOS_IFNC and vol_contratos > 0:
                        registros.append({
                            "Ativo": ATIVOS_IFNC[prefixo],
                            "Ticker_Opcao": ticker,
                            "Tipo": "Call" if tp_merc == "070" else "Put",
                            "Strike": strike,
                            "Vencimento": pd.to_datetime(vencimento, format="%Y%m%d"),
                            "Premio_Fech": preco_fech,
                            "OI_Abs": vol_contratos,
                            "Volume_Dia": vol_contratos
                        })
                df = pd.DataFrame(registros)
                if not df.empty:
                    df["Spot_Fech"] = df["Ativo"].map(spots)
                    df = df.dropna(subset=["Spot_Fech"])
                    df["Data_Ref"] = str(data_alvo)
                    return df
        except Exception as e:
            print(f"Falha B3 {data_str}: {e}")
    return pd.DataFrame()

def tentar_opcoes_net():
    headers = {"User-Agent": "Mozilla/5.0"}
    base_op = "https://opcoes.net.br"
    rota_op = "/listaopcoes/completa?idAcao="
    sufixo_op = "&listarVencimentos=true&cotacoes=true"
    registros = []

    for ativo in ATIVOS_IFNC.values():
        try:
            url = base_op + rota_op + ativo + sufixo_op
            r = requests.get(url, headers=headers, timeout=20, verify=False)
            print(f"OpcoesNet {ativo} -> Status: {r.status_code}")
            if r.status_code != 200:
                continue
            dados = r.json().get("data", {})
            spot = float(dados.get("cotacao", 0))
            if spot <= 0:
                continue
            for item in dados.get("opcoes", []):
                ticker = item[0]
                tipo = "Call" if str(item[1]).upper() == "CALL" else "Put"
                venc_str = item[2]
                strike = float(item[3])
                premio = float(item[4]) if item[4] else 0.05
                vol = int(item[6]) if item[6] else 0
                oi = int(item[7]) if item[7] else vol
                if (oi > 0 or vol > 0) and strike > 0:
                    registros.append({
                        "Ativo": ativo,
                        "Ticker_Opcao": ticker,
                        "Tipo": tipo,
                        "Strike": strike,
                        "Vencimento": pd.to_datetime(venc_str, dayfirst=True),
                        "Premio_Fech": max(premio, 0.01),
                        "OI_Abs": max(oi, vol, 1),
                        "Volume_Dia": max(vol, 1),
                        "Spot_Fech": spot
                    })
        except Exception as e:
            print(f"Fallback {ativo} erro: {e}")

    df = pd.DataFrame(registros)
    if not df.empty:
        df["Data_Ref"] = str(datetime.date.today())
    return df

if __name__ == "__main__":
    df_final = tentar_cotahist_b3()
    if df_final.empty:
        print("Tentando grade aberta OpcoesNet...")
        df_final = tentar_opcoes_net()

    if not df_final.empty:
        df_final.to_parquet(ARQUIVO_SAIDA, index=False)
        print(f"SUCESSO: {len(df_final)} series reais salvas em {ARQUIVO_SAIDA}!")
    else:
        print("ERRO: Nenhuma fonte retornou dados.")
