
import numpy as np
import pandas as pd


def predict_company_risk(data, model_bundle):

    features = model_bundle["features"]

    missing_columns = [

        col for col in features

        if col not in data.columns
    ]

    if missing_columns:

        raise ValueError(

            f"Colonnes absentes : {missing_columns}"
        )

    inputs = data[features].apply(

        pd.to_numeric,

        errors="raise"
    )

    if np.isinf(inputs.to_numpy()).any():

        raise ValueError(
            "Les valeurs infinies sont interdites"
        )

    if inputs.isna().all(axis=1).any():

        raise ValueError(
            "Aucune donnée financière disponible"
        )

    raw_scores = (

        model_bundle["pipeline"]

        .predict_proba(inputs)[:, 1]
    )

    epsilon = model_bundle["epsilon"]

    clipped = np.clip(

        raw_scores,

        epsilon,

        1 - epsilon
    )

    logits = np.log(

        clipped / (1 - clipped)

    ).reshape(-1, 1)

    calibrated = (

        model_bundle["calibrator"]

        .predict_proba(logits)[:, 1]
    )

    alerts = (

        raw_scores

        >= model_bundle["decision_threshold"]

    ).astype(int)

    return pd.DataFrame({

        "Score_brut": raw_scores,

        "Probabilite_calibree": calibrated,

        "Alerte": alerts,

        "Completude_pct":

            inputs.notna().mean(axis=1).to_numpy()
            * 100,

        "Horizon_annees":

            model_bundle["prediction_horizon_years"],

        "Modele":

            model_bundle["model_name"]

    }, index=data.index)
