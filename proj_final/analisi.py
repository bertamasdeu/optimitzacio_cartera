"""
Projecte Markowitz - Passos 1 a 7
Executa:  python analisi.py [ruta/prices.csv]
Genera a la carpeta  resultats/ :
  models.csv, llindars.csv, resum_dades.csv, eliminats.txt, rendiments.csv,
  classes.csv, preus.png, carteres.png
"""
import sys
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# ---------------------------------------------------------------- paràmetres
DIES_ANY = 252
PES_MAX = 0.40
FINESTRES_ANYS = {"curt": 2, "mitja": 6, "llarg": None}   # None = tot l'historial
POSICIO_LLINDARS = {"baix": 0.25, "mitja": 0.50, "alt": 0.75}  # entre vol_min i vol_max
MAX_BUITS_PCT = 10.0      # una columna amb més d'un 10% de buits s'elimina
MAX_FFILL = 5             # omplir com a molt 5 dies seguits (festius)
SALT_MAXIM = 0.40         # variació diària |>40%| es considera sospitosa
DIR_SORTIDA = "resultats"

CLASSES = {
    "AAPL": "Acció", "GOOGL": "Acció", "MSFT": "Acció", "JNJ": "Acció",
    "SAP.DE": "Acció", "NESN.SW": "Acció", "IBE.MC": "Acció",
    "ITX.MC": "Acció", "SAN.MC": "Acció",
    "SPY": "ETF renda variable", "VGK": "ETF renda variable",
    "VT": "ETF renda variable", "EEM": "ETF renda variable",
    "AGG": "ETF renda fixa", "IEF": "ETF renda fixa", "TLT": "ETF renda fixa",
    "LQD": "ETF renda fixa", "IEAC.L": "ETF renda fixa",
}


def primer_preu(df, c):
    """Data del primer preu vàlid d'una columna, o 'cap dada' si és buida."""
    i = df[c].first_valid_index()
    return str(i.date()) if i is not None else "cap dada (columna buida)"


# ------------------------------------------------------- PAS 1: carregar
def pas1_carregar(ruta):
    print("=" * 70, "\nPAS 1. Carregar i entendre les dades")
    df = pd.read_csv(ruta)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").set_index("Date")
    print(f"Files: {len(df)} | Actius: {df.shape[1]}")
    print(f"Rang de dates: {df.index.min().date()} -> {df.index.max().date()} "
          f"({(df.index.max() - df.index.min()).days / 365.25:.1f} anys)")
    resum = pd.DataFrame({
        "tipus": [CLASSES.get(c, "?") for c in df.columns],
        "dtype": df.dtypes.astype(str).values,
        "primer_valid": [primer_preu(df, c) for c in df.columns],
        "buits": df.isna().sum().values,
        "min": df.min().values, "mitjana": df.mean().values, "max": df.max().values,
    }, index=df.columns)
    print(resum.round(2).to_string())
    buides = [c for c in df.columns if df[c].notna().sum() == 0]
    if buides:
        print("AVÍS: columnes completament buides (es treuran al pas 2):", buides)
    desconeguts = [c for c in df.columns if c not in CLASSES]
    if desconeguts:
        print("AVÍS: columnes sense classificar:", desconeguts)
    resum.round(4).to_csv(f"{DIR_SORTIDA}/resum_dades.csv")

    # Gràfic de preus normalitzats (base 100) per detectar coses estranyes
    amb_dades = df.loc[:, df.notna().any()]
    norm = amb_dades / amb_dades.apply(lambda s: s.dropna().iloc[0]) * 100
    ax = norm.plot(figsize=(12, 6), logy=True, linewidth=0.9)
    ax.set_title("Preus normalitzats (base 100, escala log)")
    ax.legend(ncol=6, fontsize=7)
    plt.tight_layout()
    plt.savefig(f"{DIR_SORTIDA}/preus.png", dpi=120)
    plt.close()
    return df


# ------------------------------------------------------- PAS 2: netejar
def pas2_netejar(df):
    print("=" * 70, "\nPAS 2. Netejar")
    eliminats = []
    n = len(df)

    # 2.1 absents per columna i per data
    pct = df.isna().mean() * 100
    print("% de buits per columna:\n", pct.round(2).to_string())
    buits_fila = df.isna().sum(axis=1)
    print(f"Dates amb algun buit: {(buits_fila > 0).sum()} de {n}")

    # 2.2 columnes que comencen tard o amb massa buits
    for c in df.columns:
        if pct[c] > MAX_BUITS_PCT:
            eliminats.append(f"{c}: eliminada, {pct[c]:.1f}% de buits "
                             f"(límit {MAX_BUITS_PCT}%); primer preu: {primer_preu(df, c)}")
    df = df.drop(columns=[c for c in df.columns if pct[c] > MAX_BUITS_PCT])

    # 2.3 preus <= 0 -> es tracten com a buits
    mal = (df <= 0)
    if mal.values.any():
        for c in df.columns[mal.any()]:
            eliminats.append(f"{c}: {int(mal[c].sum())} preus <= 0 convertits en buit")
        df = df.mask(mal)

    # 2.4 salts impossibles
    salts = df.pct_change(fill_method=None).abs()
    for c in df.columns:
        for d in salts.index[salts[c] > SALT_MAXIM]:
            eliminats.append(f"{c}: salt de {salts.loc[d, c]*100:.0f}% el {d.date()} (revisar: pot ser un split no ajustat)")

    # 2.5 omplir festius puntuals amb l'últim preu conegut i treure files amb buits restants
    abans = len(df)
    df = df.ffill(limit=MAX_FFILL)
    df = df.dropna(how="any")
    if abans - len(df):
        eliminats.append(f"{abans - len(df)} files eliminades (buits no cobribles amb l'últim preu o columnes que comencen tard)")

    print(f"Dataset net: {df.shape[0]} files x {df.shape[1]} actius, "
          f"{df.isna().sum().sum()} buits, "
          f"{(df.index.max()-df.index.min()).days/365.25:.1f} anys")
    print("Eliminacions/avisos:" if eliminats else "Cap eliminació necessària.")
    for e in eliminats:
        print(" -", e)
    with open(f"{DIR_SORTIDA}/eliminats.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(eliminats) if eliminats else "Cap eliminació.")
    return df


# ------------------------------------------------------- PAS 3: preparar
def pas3_preparar(preus):
    print("=" * 70, "\nPAS 3. Rendiments diaris i classes")
    rend = preus.pct_change().dropna()
    classes = pd.DataFrame({
        "tipus": [CLASSES[c] for c in rend.columns],
        "classe": ["Renda fixa" if CLASSES[c] == "ETF renda fixa" else "Renda variable"
                   for c in rend.columns],
    }, index=rend.columns)
    print(classes.groupby(["classe", "tipus"]).size().to_string())
    rend.to_csv(f"{DIR_SORTIDA}/rendiments.csv")
    classes.to_csv(f"{DIR_SORTIDA}/classes.csv")
    return rend, classes


# ------------------------------------------------------- PAS 4: estimar
def pas4_estimar(rend):
    print("=" * 70, "\nPAS 4. Rendiment esperat i covariàncies per horitzó")
    est = {}
    for h, anys in FINESTRES_ANYS.items():
        finestra = rend if anys is None else rend.iloc[-int(anys * DIES_ANY):]
        mu = finestra.mean() * DIES_ANY
        cov = finestra.cov() * DIES_ANY
        est[h] = (mu, cov)
        print(f"  {h:5s}: {len(finestra)} dies ({len(finestra)/DIES_ANY:.1f} anys), "
              f"rend. esperat mitjà {mu.mean()*100:.1f}%")
    return est


# ------------------------------------------------------- PAS 5: Markowitz
def markowitz(mu, cov, llindar, w0=None):
    """Maximitza mu'w amb sqrt(w'Cov w) <= llindar, sum w = 1, 0 <= w <= 0.40.
    Retorna (pesos, rendiment, volatilitat)."""
    mu_v, S = np.asarray(mu, float), np.asarray(cov, float)
    n = len(mu_v)
    if w0 is None:
        w0 = np.full(n, 1 / n)
    cons = [
        {"type": "eq", "fun": lambda w: w.sum() - 1},
        # s'usa la variància (més suau que l'arrel) : llindar^2 - w'Sw >= 0
        {"type": "ineq", "fun": lambda w: llindar**2 - w @ S @ w},
    ]
    res = minimize(lambda w: -mu_v @ w, w0, jac=lambda w: -mu_v, method="SLSQP",
                   bounds=[(0, PES_MAX)] * n, constraints=cons,
                   options={"maxiter": 500, "ftol": 1e-12})
    w = np.clip(res.x, 0, PES_MAX)
    w[w < 1e-6] = 0
    w /= w.sum()
    return w, float(mu_v @ w), float(np.sqrt(w @ S @ w))


def comprovar(w, vol, llindar):
    assert abs(w.sum() - 1) < 1e-6, "els pesos no sumen 1"
    assert w.max() <= PES_MAX + 1e-6, "un pes supera el 40%"
    assert w.min() >= -1e-9, "pes negatiu"
    assert vol <= llindar * (1 + 1e-4), f"volatilitat {vol:.4f} > llindar {llindar:.4f}"


# ------------------------------------------------------- PAS 6: llindars
def cartera_min_vol(cov):
    S = np.asarray(cov, float)
    n = len(S)
    res = minimize(lambda w: w @ S @ w, np.full(n, 1 / n), jac=lambda w: 2 * S @ w,
                   method="SLSQP", bounds=[(0, PES_MAX)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                   options={"maxiter": 500, "ftol": 1e-14})
    w = np.clip(res.x, 0, PES_MAX); w /= w.sum()
    return w, float(np.sqrt(w @ S @ w))


def cartera_max_rend(mu, cov):
    """Màxim rendiment amb el límit del 40%: es resol de forma exacta (voraç):
    s'omplen pesos de 40% en els actius de més rendiment."""
    mu_v = np.asarray(mu, float)
    w = np.zeros(len(mu_v))
    resta = 1.0
    for i in np.argsort(-mu_v):
        p = min(PES_MAX, resta)
        w[i], resta = p, resta - p
        if resta <= 1e-12:
            break
    return w, float(np.sqrt(w @ np.asarray(cov) @ w))


def pas6_llindars(est):
    print("=" * 70, "\nPAS 6. Llindars de volatilitat")
    files, llindars = [], {}
    for h, (mu, cov) in est.items():
        _, vmin = cartera_min_vol(cov)
        _, vmax = cartera_max_rend(mu, cov)
        for r, pos in POSICIO_LLINDARS.items():
            llindars[(h, r)] = vmin + pos * (vmax - vmin)
            files.append({"horitzo": h, "risc": r, "vol_min": vmin, "vol_max": vmax,
                          "llindar": llindars[(h, r)]})
    t = pd.DataFrame(files)
    print((t.set_index(["horitzo", "risc"]) * 100).round(2).to_string(), "(en %)")
    t.to_csv(f"{DIR_SORTIDA}/llindars.csv", index=False)
    return llindars


# ------------------------------------------------------- PAS 7: 9 models
def pas7_models(est, llindars, classes):
    print("=" * 70, "\nPAS 7. Els 9 models")
    files = []
    for h, (mu, cov) in est.items():
        w_min, _ = cartera_min_vol(cov)   # punt de partida factible
        for r in POSICIO_LLINDARS:
            l = llindars[(h, r)]
            w, rend, vol = markowitz(mu, cov, l, w0=w_min)
            comprovar(w, vol, l)
            fila = {"horitzo": h, "risc": r, "llindar": l, "rendiment": rend, "volatilitat": vol,
                    "pct_renda_fixa": w[(classes["classe"] == "Renda fixa").values].sum()}
            fila.update({a: p for a, p in zip(mu.index, w)})
            files.append(fila)
    m = pd.DataFrame(files)
    m.to_csv(f"{DIR_SORTIDA}/models.csv", index=False)

    print("Coherència: renda fixa hauria de baixar de risc baix a alt")
    for h in FINESTRES_ANYS:
        sub = m[m.horitzo == h].set_index("risc").loc[list(POSICIO_LLINDARS)]
        print(f"  {h:5s}: renda fixa {sub.pct_renda_fixa.mul(100).round(0).astype(int).tolist()} %  | "
              f"rend {sub.rendiment.mul(100).round(1).tolist()} % | vol {sub.volatilitat.mul(100).round(1).tolist()} %")

    actius = list(mu.index)
    fig, axs = plt.subplots(3, 3, figsize=(15, 10), sharey=True)
    for i, h in enumerate(FINESTRES_ANYS):
        for j, r in enumerate(POSICIO_LLINDARS):
            fila = m[(m.horitzo == h) & (m.risc == r)].iloc[0]
            pes = fila[actius]; pes = pes[pes > 0].sort_values()
            axs[i, j].barh(pes.index, pes.values * 100)
            axs[i, j].set_title(f"{h} / risc {r}\nrend {fila.rendiment*100:.1f}% vol {fila.volatilitat*100:.1f}%",
                                fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{DIR_SORTIDA}/carteres.png", dpi=110)
    plt.close()
    return m


def main():
    ruta = sys.argv[1] if len(sys.argv) > 1 else "prices.csv"
    os.makedirs(DIR_SORTIDA, exist_ok=True)
    df = pas1_carregar(ruta)
    preus = pas2_netejar(df)
    rend, classes = pas3_preparar(preus)
    est = pas4_estimar(rend)
    llindars = pas6_llindars(est)
    pas7_models(est, llindars, classes)
    print("\nFet. Resultats a la carpeta", DIR_SORTIDA)


if __name__ == "__main__":
    main()
