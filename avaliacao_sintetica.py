"""Avaliação do Módulo 2 na base clínica sintética (sem validade clínica).

Validação cruzada estratificada 5x5. Reproduz a tabela de resultados do artigo:
    python avaliacao_sintetica.py
"""
import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import app

X, y = app._build_synthetic_clinical_dataset()
MRI = ["Características da MRI", "Grau Fuzzy"]
CONJUNTOS = {
    "todas": list(X.columns),
    "sem imagem": [c for c in X.columns if c not in MRI],
    "sem grau fuzzy": [c for c in X.columns if c != "Grau Fuzzy"],
    "só imagem": MRI,
}
MODELOS = {
    "Regressão logística": make_pipeline(StandardScaler(), LogisticRegression()),
    "Random Forest": app.train_multimodal_classifier_backend()[0],
    "XGBoost": app.train_xgboost_backend()[0],
}


def avaliar(modelo, colunas, repeticoes=5):
    """AUC e Brier por repetição, sempre com predições fora da dobra de treino."""
    linhas = []
    for semente in range(repeticoes):
        dobras = StratifiedKFold(5, shuffle=True, random_state=semente)
        p = cross_val_predict(clone(modelo), X[colunas], y, cv=dobras, method="predict_proba")[:, 1]
        linhas.append((roc_auc_score(y, p), brier_score_loss(y, p)))
    return np.array(linhas)


if __name__ == "__main__":
    print(f"n={len(y)} positivos={int(y.sum())} ({y.mean():.1%})")
    for nome, modelo in MODELOS.items():
        for conjunto, colunas in CONJUNTOS.items():
            r = avaliar(modelo, colunas)
            (auc, brier), (d_auc, d_brier) = r.mean(0), r.std(0, ddof=1)
            print(f"{nome:20s} {conjunto:15s} AUC {auc:.3f} ± {d_auc:.3f}  Brier {brier:.3f} ± {d_brier:.3f}")
