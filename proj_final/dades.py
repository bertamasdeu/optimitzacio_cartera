"""Descàrrega de preus amb yfinance i desament en CSV a la mateixa carpeta de l'script."""
import argparse
import os
import pandas as pd
import yfinance as yf

# Carpeta on és aquest fitxer .py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def download_to_csv(tickers, start="2014-01-01", end=None, out="prices.csv"):
    df = yf.download(tickers, start=start, end=end, interval="1d",
                     auto_adjust=True, progress=False)["Close"]

    # Si només hi ha un ticker, yfinance pot retornar una Series
    if isinstance(df, pd.Series):
        df = df.to_frame(name=tickers[0])

    # Mantenim l'ordre dels tickers demanat
    df = df[[t for t in tickers if t in df.columns]]

    # El CSV es desa a la mateixa carpeta que l'script
    out_path = os.path.join(BASE_DIR, out)
    df.to_csv(out_path)   # índex = dates (primera columna), columnes = tickers

    missing = [t for t in tickers if t not in df.columns]
    print(f"Desat {out_path}: {df.shape[0]} files x {df.shape[1]} columnes "
          f"({df.index.min().date()} -> {df.index.max().date()})")
    if missing:
        print("Tickers sense dades:", missing)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="+",
                    default=["SPY", "TLT", "IEF", "AGG", "LQD", "IEAC.L"],
                    help="Llista de tickers (canvia els per defecte pels teus)")
    ap.add_argument("--start", default="2014-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--out", default="prices.csv",
                    help="Nom del fitxer CSV (es desa al costat de l'script)")
    args = ap.parse_args()

    download_to_csv(args.tickers, args.start, args.end, args.out)