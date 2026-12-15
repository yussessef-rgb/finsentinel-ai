
import numpy as np
import pandas as pd

ALTMAN_WEIGHTS = {
    "Attr3": 0.717,
    "Attr6": 0.847,
    "Attr7": 3.107,
    "Attr8": 0.420,
    "Attr9": 0.998
}


def calculate_altman_score(data):

    ratios = data[list(ALTMAN_WEIGHTS)].copy()

    ratios = ratios.replace(
        [np.inf, -np.inf],
        np.nan
    )

    weights = pd.Series(ALTMAN_WEIGHTS)

    return ratios.mul(weights).sum(
        axis=1,
        min_count=5
    )


def classify_altman_zone(score):

    return np.select(
        [
            score.isna(),
            score < 1.23,
            score <= 2.90
        ],
        [
            "Non calculable",
            "Detresse",
            "Zone grise"
        ],
        default="Favorable"
    )


def calculate_contributions(data):

    ratios = data[list(ALTMAN_WEIGHTS)].copy()

    ratios = ratios.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return ratios.mul(
        pd.Series(ALTMAN_WEIGHTS)
    )


def generate_altman_diagnosis(data):

    result = data.copy()

    result["Altman_Z"] = calculate_altman_score(
        result
    )

    result["Altman_Zone"] = classify_altman_zone(
        result["Altman_Z"]
    )

    return result
