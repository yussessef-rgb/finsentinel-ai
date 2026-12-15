
import numpy as np

from financial_ratio_engine import (
    financial_statements,
    calculate_core_ratios
)

from stress_testing_engine import apply_stress

from prediction_engine import predict_company_risk

from altman_engine import (
    calculate_altman_score,
    classify_altman_zone
)


def evaluate_scenario(

    name,

    base,

    shocks,

    bundle,

    reference_ranges
):

    simulation = apply_stress(
        base,
        **shocks
    )

    inputs = simulation["inputs"]

    f = financial_statements(

        inputs,

        allow_cash_gap=True
    )

    result = {

        "Scenario": name,

        "Statut": simulation["status"],

        "Chiffre_affaires": f["sales"],

        "EBIT": f["ebit"],

        "Resultat_net": f["net_income"],

        "Capitaux_propres": f["equity"],

        "Tresorerie_residuelle_theorique": f["cash"],

        "Besoin_financement": simulation["funding_gap"],

        "Creances_clients": f["receivables"],

        "Score_brut": np.nan,

        "Probabilite_calibree": np.nan,

        "Altman_Z": np.nan,

        "Zone_Altman": "Non calculable",

        "Alerte": np.nan,

        "Ratios_hors_reference": np.nan,

        "Variables_hors_reference": ""
    }

    # Aucun scoring sur un bilan
    # présentant un financement non couvert

    if simulation["funding_gap"] > 0:

        return result, None

    try:

        ratios = calculate_core_ratios(
            inputs
        )

    except ValueError as error:

        result["Statut"] = (
            "Ratios non calculables : " + str(error)
        )

        return result, None

    assert ratios.notna().all().all()

    prediction = predict_company_risk(

        ratios,

        bundle

    ).iloc[0]

    altman = calculate_altman_score(
        ratios
    )

    values = ratios.iloc[0]

    ranges = reference_ranges.loc[
        values.index
    ]

    outside = (

        (values < ranges["P01"])

        | (values > ranges["P99"])
    )

    result.update({

        "Score_brut": prediction["Score_brut"],

        "Probabilite_calibree": (
            prediction["Probabilite_calibree"]
        ),

        "Alerte": prediction["Alerte"],

        "Altman_Z": altman.iloc[0],

        "Zone_Altman": (
            classify_altman_zone(altman)[0]
        ),

        "ROA": values["Attr1"],

        "Endettement": values["Attr2"],

        "Liquidite_generale": values["Attr4"],

        "Liquidite_reduite": values["Attr46"],

        "Croissance_ventes": values["Attr21"] - 1,

        "Marge_nette": values["Attr23"],

        "Capacite_remboursement": values["Attr26"],

        "Ratios_hors_reference": int(outside.sum()),

        "Variables_hors_reference": ", ".join(
            outside[outside].index
        )
    })

    return result, ratios
