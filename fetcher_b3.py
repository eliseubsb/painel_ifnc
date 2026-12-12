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

def baixar_cotahist_recente():
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "*/*"
    }
    hoje = datetime.date.today()

    for dias_atras in range(0, 8):
        data_alvo = hoje - datetime.timedelta(days=dias_atras)
        if data_alvo.weekday() >= 5:
            continue
        data_str = data_alvo.strftime("%d%m%Y")
        url = f"https://bmfbovespa.com.br{data_str}.ZIP"
        try:
            resp = requests.get(url, headers=headers, timeout=30, verify=False)
            print(f"Testando {data_str}: Status {resp.status_code} | Tamanho {len(resp.content)}")
            if resp.status_code == 200 and len(resp.content) > 10000:
                print(f"Arquivo encontrado: COTAHIST_D{data_str}.ZIP")
                return resp.content, data_alvo
        except Exception as e:
            print(f"Tentativa {data_str} falhou: {e}")
    return None, None

def processar_cotahist_bytes(conteudo_zip):
    registros = []
    spots_fechamento = {}

    with zipfile.ZipFile(io.BytesIO(conteudo_zip)) as z:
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
            spots_fechamento[ticker] = preco_fech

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
        df["Spot_Fech"] = df["Ativo"].map(spots_fechamento)
        df = df.dropna(subset=["Spot_Fech"])
    return df

if __name__ == "__main__":
    conteudo, data_ref = baixar_cotahist_recente()
    if conteudo:
        df = processar_cotahist_bytes(conteudo)
        if not df.empty:
            df["Data_Ref"] = str(data_ref)
            df.to_parquet(ARQUIVO_SAIDA, index=False)
            print(f"Sucesso: {len(df)} series salvas em {ARQUIVO_SAIDA}")
        else:
            print("Nenhuma serie liquida encontrada.")
    else:
        print("Nao foi possivel baixar o arquivo da B3 hoje.")
