
import numpy as np
import pandas as pd
import shap


def transform_financial_data(data, bundle):

    features = bundle["features"]

    inputs = data[features].apply(
        pd.to_numeric,
        errors="raise"
    )

    if np.isinf(inputs.to_numpy()).any():
        raise ValueError("Valeurs infinies interdites")

    if inputs.isna().all(axis=1).any():
        raise ValueError("Aucune information disponible")

    preprocessor = bundle["pipeline"][:-1]

    transformed = preprocessor.transform(inputs)

    names = preprocessor.get_feature_names_out(
        features
    )

    return pd.DataFrame(
        transformed,
        columns=names,
        index=data.index
    )


def build_explainer(bundle, background_matrix):

    model = bundle["pipeline"].named_steps["model"]

    return shap.TreeExplainer(

        model,

        data=np.asarray(background_matrix),

        feature_perturbation="interventional",

        model_output="probability"
    )


def explain_financial_data(data, bundle, explainer):

    transformed = transform_financial_data(
        data, bundle
    )

    matrix = transformed.to_numpy()

    values = explainer.shap_values(matrix)

    expected = np.asarray(
        explainer.expected_value
    ).reshape(-1)

    # Compatibilité avec plusieurs formats SHAP
    # et sélection de la classe positive

    if isinstance(values, list):

        assert len(values) == 2
        values = np.asarray(values[1])
        base_value = float(expected[1])

    else:

        values = np.asarray(values)

        if values.ndim == 3:

            assert values.shape[2] == 2

            values = values[:, :, 1]

            base_value = float(expected[1])

        elif values.ndim == 2:

            assert len(expected) == 1

            base_value = float(expected[0])

        else:
            raise ValueError("Format SHAP inattendu")

    assert values.shape == matrix.shape

    raw_scores = bundle["pipeline"].predict_proba(
        data[bundle["features"]]
    )[:, 1]

    reconstructed = (
        base_value + values.sum(axis=1)
    )

    np.testing.assert_allclose(

        reconstructed,

        raw_scores,

        rtol=1e-4,

        atol=1e-5,

        err_msg="Les contributions SHAP ne reconstruisent pas le score"
    )

    explanation = shap.Explanation(

        values=values,

        base_values=np.full(
            len(data), base_value
        ),

        data=matrix,

        feature_names=list(
            transformed.columns
        )
    )

    return explanation
