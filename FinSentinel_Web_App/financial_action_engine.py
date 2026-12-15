
import pandas as pd


INVESTIGATION_RULES = {

    "Rentabilité": (
        "Examiner les marges, les pertes récurrentes "
        "et la structure des charges."
    ),

    "Liquidité": (
        "Analyser la trésorerie prévisionnelle, "
        "le besoin en fonds de roulement "
        "et les échéances à court terme."
    ),

    "Solvabilité": (
        "Examiner les capitaux propres, "
        "l'endettement et la structure financière."
    ),

    "Couverture": (
        "Vérifier les flux de trésorerie disponibles "
        "et la capacité de remboursement."
    ),

    "Activité": (
        "Examiner les délais clients, les stocks "
        "et l'efficacité opérationnelle."
    ),

    "Structure et croissance": (
        "Examiner l'évolution du chiffre d'affaires "
        "et les besoins de financement."
    )
}


def generate_investigation_plan(details, max_actions=5):

    positive = details.loc[

        details["Contribution_SHAP"] > 0

    ].copy()

    positive = positive.sort_values(

        "Contribution_SHAP",

        ascending=False
    )

    actions = []

    used_topics = set()

    for _, row in positive.iterrows():

        if (

            row["Donnee_originale_manquante"]

            or row["Est_indicateur_manquant"]
        ):

            topic = "Qualité - " + row[
                "Variable_origine"
            ]

            if row["Donnee_originale_manquante"]:

                action = (

                    "Collecter et vérifier "
                    "l'information comptable manquante : "

                    + row["Indicateur"]
                )

            else:

                action = (

                    "Vérifier la qualité de l'information "
                    "et l'influence du mécanisme "
                    "de données manquantes."
                )

        else:

            topic = row["Famille"]

            action = INVESTIGATION_RULES.get(

                topic,

                "Approfondir le diagnostic financier."
            )

        if topic in used_topics:
            continue

        used_topics.add(topic)

        actions.append({

            "Priorite": len(actions) + 1,

            "Dimension": topic,

            "Facteur_declencheur": row["Indicateur"],

            "Contribution_points": (
                row["Contribution_SHAP"] * 100
            ),

            "Investigation": action
        })

        if len(actions) >= max_actions:
            break

    return pd.DataFrame(

        actions,

        columns=[

            "Priorite",

            "Dimension",

            "Facteur_declencheur",

            "Contribution_points",

            "Investigation"
        ]
    )
