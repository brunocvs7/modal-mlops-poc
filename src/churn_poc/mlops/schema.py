"""Descobre quais colunas brutas um modelo treinado exige na inferência."""

import pandas as pd
from sklearn.pipeline import Pipeline

from churn_poc.data import clean
from churn_poc.features import build_features

PROBE_ROWS = 50


def required_columns(model: Pipeline, raw: pd.DataFrame, target: str) -> list[str]:
    """Retorna as colunas brutas sem as quais `model.predict` falha.

    Remove uma coluna por vez de uma amostra pequena e tenta predizer. Funciona para qualquer
    combinação de `build_features` + `Pipeline`, sem precisar manter uma lista à mão: se a v2
    passa a usar uma coluna nova, ela aparece aqui sozinha.
    """
    base = clean(raw).drop(columns=[target], errors="ignore").head(PROBE_ROWS)
    if base.empty:
        raise ValueError("não há linhas para descobrir as colunas exigidas pelo modelo")
    required = []
    for column in base.columns:
        try:
            model.predict(build_features(base.drop(columns=[column])))
        except (KeyError, ValueError):
            required.append(column)
    return required
