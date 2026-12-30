"""Avaliação do Módulo 2 em pacientes reais do SCIMS (versão pública 2021). Mostra só totais e métricas.

Os dados não acompanham este repositório. Peça acesso em
https://sites.uab.edu/nscisc/nscisc-database-public-use e informe o zip recebido:
    python avaliacao_scims.py NSCISC_Public_Data_2021.zip
Também regrava modelo_scims.json, que guarda só coeficientes, médias e desvios, sem registro de paciente.
"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

import app

AIS, GRAUS = "Escala ASIA", list("ABCD")
BRACOS, PERNAS = ["C5", "C6", "C7", "C8", "T1"], ["L2", "L3", "L4", "L5", "S1"]
IMAGEM_NEUTRA = 0.40  # o SCIMS não tem imagem: média do escore na base sintética


def ler(z, nome, colunas):
    membro = next(n for n in z.namelist() if n.endswith(nome) and not n.startswith("__MACOSX"))
    with z.open(membro) as f:
        return pd.read_csv(f, usecols=colunas, dtype=str, encoding="latin-1").apply(lambda c: c.str.strip())


def preparar(caminho):
    """Exame na entrada da reabilitação, 16 anos ou mais, AIS A a D, seis variáveis completas."""
    musculos = {m: [f"AASA{m}R{lado}" for lado in "RL"] for m in BRACOS + PERNAS}
    colunas = sum(musculos.values(), [])
    with zipfile.ZipFile(caminho) as z:
        f1 = ler(z, "f1_public_2021.csv", ["UniID", "AInjDt", "AInjAge", "AI2RhADa", "ANurLvlR", "AASAImRb", *colunas])
        f2 = ler(z, "f2_public_2021.csv", ["UniID", "BYear", "BASAImp", "BWlk150"])
    d = f1.merge(f2[pd.to_numeric(f2.BYear, errors="coerce") == 1], on="UniID", how="left", validate="1:1")
    forca = d[colunas].apply(pd.to_numeric, errors="coerce")
    forca = forca.where((forca >= 0) & (forca <= 5))  # 8 e 9 são códigos de dado ausente

    def soma(membro):
        return forca[sum((musculos[m] for m in membro), [])].sum(axis=1, skipna=False)

    nivel = d.ANurLvlR.str.extract(r"^([CTLS])0?(\d+)$").fillna("").agg("".join, axis=1)
    dias = pd.to_numeric(d.AI2RhADa, errors="coerce")
    X = pd.DataFrame({
        "Força Motora — Membros Superiores (UEMS)": soma(BRACOS),
        "Força Motora — Membros Inferiores (LEMS)": soma(PERNAS),
        AIS: d.AASAImRb.map({g: app.asia_to_numeric(g) for g in GRAUS}),
        "Nível Neurológico": nivel.map({n: app.neuro_level_to_numeric(n) for n in app.NEURO_LEVELS}),
        "Idade": pd.to_numeric(d.AInjAge.str.extract(r"(\d+)")[0], errors="coerce"),
        "Tempo desde o Trauma (dias)": dias.where(dias.between(1, 365)),
    })
    ok = X.notna().all(axis=1) & X["Idade"].ge(16)
    ordem = {g: i for i, g in enumerate("ABCDE")}
    melhora = (d.BASAImp.map(ordem) - d.AASAImRb.map(ordem)).gt(0).astype(float).where(d.BASAImp.isin(list("ABCDE")))
    desfechos = {"melhora_ais": melhora[ok], "marcha_150_pes": d.BWlk150.map({"0": 0.0, "1": 1.0})[ok]}
    print(f"Form I: {len(d)}; elegíveis: {ok.sum()}")
    return X[ok], desfechos, pd.to_numeric(d.AInjDt, errors="coerce")[ok], d.AASAImRb[ok]


def modelos():
    def logistica(**resto):
        return make_pipeline(make_column_transformer((OneHotEncoder(), [AIS]), **resto), LogisticRegression(max_iter=1000))

    # Sem class_weight: reponderar classes distorce a probabilidade prevista
    return {
        "Só AIS": logistica(),
        "Regressão logística": logistica(remainder=StandardScaler()),
        "Random Forest": RandomForestClassifier(300, max_depth=8, min_samples_leaf=20, random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.9,
                                 colsample_bytree=0.9, random_state=42, eval_metric="logloss"),
    }


def poc(x):
    """Probabilidade dos modelos sintéticos do app, com o escore de imagem fixo."""
    x = x.assign(**{"Características da MRI": IMAGEM_NEUTRA, "Grau Fuzzy": app.fuzzy_anomaly(IMAGEM_NEUTRA)["grade"]})
    treinados = {"PoC, Random Forest": app.train_multimodal_classifier_backend()[0], "PoC, XGBoost": app.train_xgboost_backend()[0]}
    return {n: m.predict_proba(x[list(m.feature_names_in_)])[:, 1] for n, m in treinados.items()}


def ic(f, n, reps=500):
    rng = np.random.default_rng(0)
    return np.percentile([f(rng.integers(0, n, n)) for _ in range(reps)], [2.5, 97.5])


def inclinacao(y, p):
    """Inclinação da recalibração logística (ideal: 1)."""
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return LogisticRegression(C=1e9).fit(np.log(p / (1 - p))[:, None], y).coef_[0, 0]


def linha(nome, y, p):
    auc, (a, b) = roc_auc_score(y, p), ic(lambda i: roc_auc_score(y[i], p[i]), len(y))
    brier = brier_score_loss(y, p)
    print(f"  {nome:20s} AUC {auc:.3f} ({a:.3f}-{b:.3f})  Brier {brier:.3f}  inclinação {inclinacao(y, p):.2f}")
    return {"auc": round(auc, 3), "auc_ic95": [round(a, 3), round(b, 3)], "brier": round(brier, 3), "n": len(y)}


def exportar(modelo, x, metricas):
    """Regressão logística como tabela de números, para o app calcular sem os dados."""
    transforma, regressao = modelo[0], modelo[-1]
    escala = transforma.named_transformers_["remainder"]
    graus = [round(float(b), 6) for b in regressao.coef_[0, :len(GRAUS)]]
    frequencia = x[AIS].value_counts(normalize=True).sort_index().to_numpy()
    return {
        "intercepto": round(float(regressao.intercept_[0]), 6),
        "ais": dict(zip(GRAUS, graus)),
        "ais_media": round(float(frequencia @ graus), 6),
        "variaveis": {n: {"coef": round(float(b), 6), "media": round(float(m), 6), "desvio": round(float(s), 6)}
                      for n, b, m, s in zip(escala.feature_names_in_, regressao.coef_[0, len(GRAUS):], escala.mean_, escala.scale_)},
        "teste": metricas,
    }


def main(caminho):
    X, desfechos, ano, ais = preparar(caminho)
    saida = {"fonte": "SCIMS/NSCISC, versão 2021ARPublic", "modelo": "Regressão logística, lesões até 2015; teste com lesões de 2016 em diante",
             "dias_p99": int(X["Tempo desde o Trauma (dias)"].quantile(0.99)), "desfechos": {}}
    for desfecho, alvo in desfechos.items():
        tem = alvo.notna().to_numpy()
        x, y, a, g = X[tem], alvo[tem].astype(int).to_numpy(), ano[tem].to_numpy(), ais[tem].to_numpy()
        print(f"\n### {desfecho}: n={len(y)}, eventos={y.sum()} ({y.mean():.1%})")
        print("PoC treinada na base sintética, todos os pacientes")
        sinteticos = poc(x)
        for nome, p in sinteticos.items():
            linha(nome, y, p)
        rf = sinteticos["PoC, Random Forest"]
        print("  Por AIS inicial (n, observado, previsto):", {k: (int((g == k).sum()), f"{y[g == k].mean():.1%}", f"{rf[g == k].mean():.1%}") for k in GRAUS})

        print("Retreinados, validação cruzada 5x5")
        p = {n: np.mean([cross_val_predict(clone(m), x, y, cv=StratifiedKFold(5, shuffle=True, random_state=r),
                                          method="predict_proba")[:, 1] for r in range(5)], axis=0) for n, m in modelos().items()}
        for nome, v in p.items():
            linha(nome, y, v)

        def ganho(i):
            return roc_auc_score(y[i], p["XGBoost"][i]) - roc_auc_score(y[i], p["Regressão logística"][i])

        lim = ic(ganho, len(y))
        print(f"  XGBoost menos regressão logística: {ganho(np.arange(len(y))):+.3f} ({lim[0]:+.3f} a {lim[1]:+.3f})")
        print("  AUC do XGBoost dentro de cada AIS:", {k: round(roc_auc_score(y[g == k], p["XGBoost"][g == k]), 3) for k in GRAUS})
        z = X.assign(ano=ano)  # peso inverso da probabilidade de ter o desfecho registrado
        obs = clone(modelos()["Regressão logística"]).fit(z, tem).predict_proba(z)[:, 1]
        w = (tem.mean() / obs)[tem]
        print("  AUC corrigida pelas perdas:", {n: round(roc_auc_score(y, v, sample_weight=w), 3) for n, v in p.items()})

        treino, teste = a <= 2015, a >= 2016
        print(f"Teste temporal: treino até 2015 (n={treino.sum()}), teste 2016+ (n={teste.sum()}, eventos={y[teste].sum()})")
        for nome, v in sinteticos.items():
            linha(nome, y[teste], v[teste])
        for nome, m in modelos().items():
            m.fit(x[treino], y[treino])
            metricas = linha(nome, y[teste], m.predict_proba(x[teste])[:, 1])
            if nome == "Regressão logística":
                saida["desfechos"][desfecho] = exportar(m, x[treino], metricas)
        s = np.abs(shap.TreeExplainer(modelos()["XGBoost"].fit(x, y)).shap_values(x)).mean(0)
        print("SHAP médio absoluto do XGBoost:", {n: round(float(v), 2) for n, v in sorted(zip(x.columns, s), key=lambda i: -i[1])})
    Path(__file__).with_name("modelo_scims.json").write_text(json.dumps(saida, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
