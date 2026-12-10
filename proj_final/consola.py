"""
Projecte Markowitz - Pas 8: programa per consola.
Requereix haver executat abans analisi.py (genera resultats/models.csv).
"""
import os
import sys
import pandas as pd

RUTA_MODELS = os.path.join("resultats", "models.csv")
RISCOS = {"baix": "baix", "mitja": "mitja", "mitjà": "mitja", "alt": "alt"}
HORITZONS = {"curt": "curt", "mitja": "mitja", "mitjà": "mitja", "llarg": "llarg"}
COLUMNES_INFO = {"horitzo", "risc", "llindar", "rendiment", "volatilitat", "pct_renda_fixa"}


def demana_opcio(text, opcions):
    while True:
        r = input(text).strip().lower()
        if r in opcions:
            return opcions[r]
        print(f"  Entrada no vàlida. Opcions: {', '.join(sorted(set(opcions)))}")


def demana_pressupost():
    while True:
        r = input("Pressupost en euros (Enter per ometre): ").strip().replace(",", ".")
        if r == "":
            return None
        try:
            v = float(r)
            if v > 0:
                return v
        except ValueError:
            pass
        print("  Introdueix un nombre positiu o deixa-ho en blanc.")


def main():
    if not os.path.exists(RUTA_MODELS):
        sys.exit("No trobo resultats/models.csv. Executa primer: python analisi.py prices.csv")
    models = pd.read_csv(RUTA_MODELS)

    print("=== Optimitzador de carteres (Markowitz) ===")
    pressupost = demana_pressupost()
    risc = demana_opcio("Nivell de risc (baix/mitjà/alt): ", RISCOS)
    horitzo = demana_opcio("Horitzó (curt/mitjà/llarg): ", HORITZONS)

    fila = models[(models.risc == risc) & (models.horitzo == horitzo)].iloc[0]
    pesos = fila.drop(labels=list(COLUMNES_INFO)).astype(float)
    pesos = pesos[pesos > 1e-6].sort_values(ascending=False)

    print(f"\nCartera: risc {risc}, horitzó {horitzo}")
    print("-" * 44)
    for actiu, p in pesos.items():
        linia = f"{actiu:10s} {p*100:6.2f} %"
        if pressupost:
            linia += f"   {p*pressupost:12,.2f} €"
        print(linia)
    print("-" * 44)
    print(f"Rendiment esperat anual: {fila.rendiment*100:.2f} %")
    print(f"Volatilitat anual:       {fila.volatilitat*100:.2f} %")
    print("Nota: basat en rendiments passats; no és assessorament financer.")


if __name__ == "__main__":
    main()
