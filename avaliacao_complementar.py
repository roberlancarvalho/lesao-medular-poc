"""Análises complementares do Módulo 2 no SCIMS: exclusões, ganho motor, calibração, subgrupos e perdas.

Mostra só totais e métricas e oculta grupos com menos de 10 pacientes. Usa o mesmo zip de avaliacao_scims.py:
    python avaliacao_complementar.py NSCISC_Public_Data_2021.zip
"""
import sys
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

import avaliacao_scims as base

LEMS = "Força Motora — Membros Inferiores (LEMS)"
UEMS = "Força Motora — Membros Superiores (UEMS)"


def ic(f, n, reps=500):
    a, b = base.ic(f, n, reps)
    return f"{f(np.arange(n)):.3f} ({a:.3f} a {b:.3f})"


def auc(y, p, reps=500):
    return ic(lambda i: roc_auc_score(y[i], p[i]), len(y), reps)


def intercepto(y, p):
    """Intercepto da recalibração logística com inclinação fixa em 1 (ideal: 0)."""
    p = np.clip(p, 1e-4, 1 - 1e-4)
    logito, k = np.log(p / (1 - p)), 0.0
    for _ in range(30):
        u = 1 / (1 + np.exp(-(logito + k)))
        k += (y - u).sum() / (u * (1 - u)).sum()
    return k


def ler_extras(caminho, X):
    """Sexo, raça e escore motor (0 a 100) em um ano, na ordem de X; mostra as exclusões."""
    musculos = [f"AASA{m}R{lado}" for m in base.BRACOS + base.PERNAS for lado in "RL"]
    ano1 = [f"BASA{m}{lado}" for m in base.BRACOS + base.PERNAS for lado in ("Rt", "Lf")]
    with zipfile.ZipFile(caminho) as z:
        f1 = base.ler(z, "f1_public_2021.csv", ["UniID", "ASex", "ARace", "AInjAge", "AInjDt", "AASAImRb", *musculos])
        f2 = base.ler(z, "f2_public_2021.csv", ["UniID", "BYear", *ano1])
    criterios = {
        "16 anos ou mais": pd.to_numeric(f1.AInjAge.str.extract(r"(\d+)")[0], errors="coerce").ge(16),
        "AIS A a D na reabilitação": f1.AASAImRb.isin(base.GRAUS),
        "escore motor completo": f1[musculos].apply(pd.to_numeric, errors="coerce").apply(lambda c: c.between(0, 5)).all(axis=1),
        "nível e tempo válidos": pd.Series(f1.index.isin(X.index), f1.index),
    }
    resta = pd.Series(True, f1.index)
    for nome, criterio in criterios.items():
        antes, resta = resta.sum(), resta & criterio
        print(f"  {nome}: saem {antes - resta.sum()}, restam {resta.sum()}")
    print("  lesões antes de 2000:", (pd.to_numeric(f1.AInjDt, errors="coerce") < 2000).sum())
    f1 = f1.loc[X.index]
    f2 = f2[pd.to_numeric(f2.BYear, errors="coerce") == 1].set_index("UniID").reindex(f1.UniID)
    motor = f2[ano1].apply(pd.to_numeric, errors="coerce")
    return f1.ASex, f1.ARace, motor.where((motor >= 0) & (motor <= 5)).sum(axis=1, skipna=False).to_numpy()


def binario(nome, alvo, X, ano, ais, sexo, raca):
    tem = alvo.notna().to_numpy()
    x, y, a, g = X[tem], alvo[tem].astype(int).to_numpy(), ano[tem].to_numpy(), ais[tem].to_numpy()
    treino, teste = a <= 2015, a >= 2016
    print(f"\n### {nome}: treino {treino.sum()} ({y[treino].sum()} eventos), teste {teste.sum()} ({y[teste].sum()})")
    sinteticos, lems = base.poc(x), x[LEMS].to_numpy()
    for grupo, k in {"todos": tem[tem], "sem AIS D": g != "D"}.items():
        for m, p in sinteticos.items():
            dif = ic(lambda i: roc_auc_score(y[k][i], p[k][i]) - roc_auc_score(y[k][i], lems[k][i]), k.sum())
            print(f"  {m}, {grupo}: AUC {auc(y[k], p[k])}; menos só LEMS {dif}")

    modelos = {**base.modelos(), "Regressão, AIS como número": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))}
    yt, p = y[teste], {n: clone(m).fit(x[treino], y[treino]).predict_proba(x[teste])[:, 1] for n, m in modelos.items()}
    z = X.assign(ano=ano)  # peso inverso da probabilidade de ter o desfecho registrado
    peso = 1 / base.modelos()["Regressão logística"].fit(z, tem).predict_proba(z)[tem, 1][teste]
    print("Teste temporal")
    for n, v in p.items():
        print(f"  {n}: AUC {roc_auc_score(yt, v):.3f}, ponderada {roc_auc_score(yt, v, sample_weight=peso):.3f};",
              "intercepto", ic(lambda i: intercepto(yt[i], v[i]), len(yt), 200) + ";",
              "inclinação", ic(lambda i: base.inclinacao(yt[i], v[i]), len(yt), 200))
    for m, n in (("Regressão logística", "Só AIS"), ("XGBoost", "Regressão logística"), ("Regressão logística", "Regressão, AIS como número")):
        print(f"  {m} menos {n}:", ic(lambda i: roc_auc_score(yt[i], p[m][i]) - roc_auc_score(yt[i], p[n][i]), len(yt)))

    print("Subgrupos, validação cruzada 5x5 (n, observado, previsto e AUC da regressão; AUC do XGBoost)")
    cv = {n: np.mean([cross_val_predict(clone(modelos[n]), x, y, cv=StratifiedKFold(5, shuffle=True, random_state=r),
                                        method="predict_proba")[:, 1] for r in range(5)], axis=0) for n in ("Regressão logística", "XGBoost")}
    s, r, idade = sexo[tem].to_numpy(), raca[tem].to_numpy(), x["Idade"].to_numpy()
    cervical = x["Nível Neurológico"].to_numpy() < base.app.neuro_level_to_numeric("T1")
    grupos = {**{f"AIS {k}": g == k for k in base.GRAUS}, "homens": s == "1", "mulheres": s == "2", "brancos": r == "1", "negros": r == "2",
              "abaixo de 60 anos": idade < 60, "60 anos ou mais": idade >= 60, "cervical": cervical, "não cervical": ~cervical}
    for n, k in grupos.items():
        if min(y[k].sum(), (1 - y[k]).sum()) < 10:
            print(f"  {n}: omitido (menos de 10)")
            continue
        lr, xgb = cv["Regressão logística"][k], cv["XGBoost"][k]
        print(f"  {n}: {k.sum()}, {y[k].mean():.1%}, {lr.mean():.1%}, {auc(y[k], lr, 300)}; {auc(y[k], xgb, 300)}")


def ganho_motor(X, ano, motor):
    """Ganho motor em um ano e fração do déficit recuperada; exclui quem já começa com 100 pontos."""
    inicial = (X[UEMS] + X[LEMS]).to_numpy()
    tem = ~np.isnan(motor) & (inicial < 100)
    x, a, ganho = X[tem], ano[tem].to_numpy(), (motor - inicial)[tem]
    treino, teste = a <= 2015, a >= 2016
    print(f"\n### ganho motor: n={tem.sum()}, teste {teste.sum()}, quartis {np.percentile(ganho, [25, 50, 75])}")
    linear = make_pipeline(make_column_transformer((OneHotEncoder(), [base.AIS]), remainder=StandardScaler()), LinearRegression())
    xgb = XGBRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, random_state=42)
    for nome, y in {"ganho": ganho, "fração do déficit": ganho / (100 - inicial[tem])}.items():
        p = {**base.poc(x[teste]), "Só LEMS": x[LEMS].to_numpy()[teste],
             **{n: m.fit(x[treino], y[treino]).predict(x[teste]) for n, m in (("Regressão linear", linear), ("XGBoost", xgb))}}
        yt = y[teste]
        for n, v in p.items():
            print(f"  {nome}, {n}: rho", ic(lambda i: spearmanr(yt[i], v[i])[0], len(yt)))
        for m, n in (("PoC, Random Forest", "Só LEMS"), ("PoC, XGBoost", "Só LEMS"), ("XGBoost", "Regressão linear")):
            print(f"  {nome}, {m} menos {n}:", ic(lambda i: spearmanr(yt[i], p[m][i])[0] - spearmanr(yt[i], p[n][i])[0], len(yt)))


def main(caminho):
    X, desfechos, ano, ais = base.preparar(caminho)
    sexo, raca, motor = ler_extras(caminho, X)
    recente = ano >= 2020
    print(f"  lesões em 2020 e 2021: {recente.sum()}, com AIS em um ano: {desfechos['melhora_ais'][recente].notna().sum()}")
    ganho_motor(X, ano, motor)
    for nome, alvo in desfechos.items():
        binario(nome, alvo, X, ano, ais, sexo, raca)


if __name__ == "__main__":
    main(sys.argv[1])
