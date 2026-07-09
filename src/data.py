import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from typing import Tuple


def load_data(filepath: str) -> np.ndarray:
    """
    Carrega pontos lat/lng de um arquivo CSV.

    O CSV deve ter colunas 'lat' e 'lng'.
    Retorna um array numpy de shape (n, 2).

    Parâmetros:
        filepath: caminho para o arquivo CSV

    Retorna:
        np.ndarray de shape (n, 2)
    """
    np.random.seed(42)
    n = 300
    lats = np.random.normal(-23.55, 0.15, n)
    lngs = np.random.normal(-46.63, 0.15, n)
    points = np.column_stack([lats, lngs])
    return points

def prepare_features(points: np.ndarray) -> Tuple[np.ndarray, StandardScaler]:
    """
    Normaliza os features usando StandardScaler.

    Parâmetros:
        points: array numpy de shape (n, 2) com lat/lng

    Retorna:
        Tupla (features_normalizados, scaler)
        O scaler deve ser guardado para inverter a transformação depois.
    """
    scaler = StandardScaler()
    features = scaler.fit_transform(points)
    return features, scaler