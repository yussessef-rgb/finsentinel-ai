
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import json

from pathlib import Path

from financial_ratio_engine import (
    calculate_core_ratios,
    financial_statements
)

from prediction_engine import predict_company_risk

from altman_engine import (
    calculate_altman_score,
    classify_altman_zone
)

from stress_testing_engine import apply_stress
from scenario_analysis_engine import evaluate_scenario

st.set_page_config(
    page_title="FinSentinel AI",
    page_icon="🛡️",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
MODELS = ROOT / "models"

TEAL = "#45D4B5"
RED = "#F18B81"
BLUE = "#649BD6"

st.markdown("""
<style>
.stApp {
    background: #091422;
    color: #E6EDF5;
}
[data-testid="stSidebar"] {
    background: #101F31;
    border-right: 1px solid #25384D;
}
.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}
[data-testid="stMetric"] {
    background: #14263A;
    border: 1px solid #284058;
    padding: 18px;
    border-radius: 14px;
}
[data-testid="stMetricValue"] {
    color: #45D4B5;
}
.hero {
    background: linear-gradient(120deg,#142E42,#103D40);
    border: 1px solid #31566B;
    padding: 32px;
    border-radius: 20px;
    margin-bottom: 25px;
}
.hero h1 {
    font-size: 2.5rem;
    color: #FFFFFF;
}
.eyebrow {
    color: #45D4B5;
    font-size: 12px;
    letter-spacing: 2px;
    font-weight: 700;
}
.stButton > button {
    border-radius: 10px;
    font-weight: 600;
}
h1,h2,h3 {
    letter-spacing: -0.5px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def read_json(filename):
    return json.loads(
        (ASSETS / filename).read_text(encoding="utf-8")
    )


@st.cache_data
def load_config():
    return json.loads(
        (MODELS / "final_config.json")
        .read_text(encoding="utf-8")
    )


CONFIG = load_config()

SCOPES = {
    "Core": CONFIG["primary_operational"],
    "Advanced": CONFIG["primary_scientific"]
}


@st.cache_resource
def get_bundle(scope):
    name = SCOPES[scope]
    filename = CONFIG["models"][name]["filename"]

    bundle = joblib.load(MODELS / filename)

    if bundle["protocol_hash"] != CONFIG["protocol_hash"]:
        raise ValueError("Modèle incompatible avec le protocole.")

    return bundle


@st.cache_data
def get_dictionary():
    return pd.read_csv(
        ASSETS / "FinSentinel_Data_Dictionary.csv"
    ).set_index("Variable")


DICTIONARY = get_dictionary()
ATLAS = read_json("atlas_base_company.json")
SCENARIOS = read_json("stress_scenarios.json")


def label_of(variable):
    if variable in DICTIONARY.index:
        return DICTIONARY.loc[variable, "Indicateur"]
    return variable


def report_table(name):
    path = ASSETS / f"{name}.csv"
    return pd.read_csv(path) if path.exists() else None


def get_ranges(scope):
    filename = (
        "FinSentinel_Core_Reference_Ranges.csv"
        if scope == "Core"
        else "advanced_reference_ranges.csv"
    )

    path = ASSETS / filename

    if path.exists():
        return pd.read_csv(path, index_col=0)

    return None


def validate_ratios(data, bundle):
    required = bundle["features"]

    missing = [c for c in required if c not in data.columns]

    if missing:
        raise ValueError(f"Colonnes absentes : {missing}")

    x = data[required].apply(
        pd.to_numeric, errors="coerce"
    )

    if not np.isfinite(x.to_numpy()).all():
        raise ValueError(
            "Tous les ratios doivent être numériques, "
            "finis et renseignés."
        )

    return x


def check_ranges(x, scope):
    ranges = get_ranges(scope)

    if ranges is None:
        return []

    result = []

    for col in x.columns:
        if col not in ranges.index:
            continue

        value = x.iloc[0][col]

        if (
            value < ranges.loc[col, "P01"]
            or value > ranges.loc[col, "P99"]
        ):
            result.append(label_of(col))

    return result


def financial_alerts(data):
    f = financial_statements(data)
    messages = []

    if f["net_income"] < 0:
        messages.append("Résultat net négatif.")

    if f["working_capital"] < 0:
        messages.append("Fonds de roulement net négatif.")

    if f["equity"] <= 0:
        messages.append("Capitaux propres non positifs.")

    if f["short_liabilities"] > 0:
        ratio = f["cash"] / f["short_liabilities"]

        if ratio < .20:
            messages.append(
                "Trésorerie inférieure à 20 % du passif courant "
                "(seuil indicatif de surveillance)."
            )

    return messages


def hero(title, subtitle):
    st.markdown(
        f'<div class="hero">'
        f'<div class="eyebrow">FINSENTINEL AI</div>'
        f'<h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True
    )


def notice():
    st.caption(
        "Prototype de recherche entraîné sur des données "
        "historiques polonaises. Non validé extérieurement "
        "au Maroc. Les scores ne constituent pas une "
        "certification de solvabilité."
    )


def style_chart(fig):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#D8E5F3",
        margin=dict(l=20, r=20, t=35, b=20)
    )
    return fig


def download_csv(data, filename):
    st.download_button(
        "Télécharger les résultats",
        data.to_csv(index=False).encode("utf-8-sig"),
        file_name=filename,
        mime="text/csv"
    )


@st.cache_resource
def get_explainer(scope):
    from explainability_engine import build_explainer

    bundle = get_bundle(scope)

    with np.load(
        ASSETS / f"background_{scope.lower()}.npz",
        allow_pickle=False
    ) as file:
        background = file["background"]

    return build_explainer(bundle, background)


def explain_company(x, scope):
    from explainability_engine import explain_financial_data

    from financial_action_engine import (
        generate_investigation_plan
    )

    bundle = get_bundle(scope)

    explanation = explain_financial_data(
        x, bundle, get_explainer(scope)
    )

    records = []

    for j, feature in enumerate(explanation.feature_names):
        variable = feature.replace("missingindicator_", "", 1)

        contribution = float(explanation.values[0, j])

        records.append({
            "Indicateur": label_of(variable),
            "Variable_origine": variable,
            "Famille": DICTIONARY.loc[variable, "Famille"],
            "Contribution_SHAP": contribution,
            "Contribution_points": contribution * 100,
            "Donnee_originale_manquante": False,
            "Est_indicateur_manquant":
                feature.startswith("missingindicator_")
        })

    details = pd.DataFrame(records)
    details["Impact"] = details["Contribution_points"].abs()

    top = details.nlargest(12, "Impact").copy()

    fig = px.bar(
        top.sort_values("Contribution_points"),
        x="Contribution_points",
        y="Indicateur",
        orientation="h",
        color=top.sort_values("Contribution_points")[
            "Contribution_points"
        ].gt(0).map({True:"Aggravant", False:"Protecteur"}),
        color_discrete_map={
            "Aggravant": RED,
            "Protecteur": TEAL
        }
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

    st.caption(
        "Contributions SHAP en points du score brut, "
        "avant calibration. Interprétation non causale."
    )

    st.subheader("Plan d'investigation financière")

    actions = generate_investigation_plan(details)

    st.dataframe(
        actions,
        use_container_width=True,
        hide_index=True
    )

    return details


def show_diagnosis(x, scope, company_name, statements=None):
    bundle = get_bundle(scope)
    x = validate_ratios(x, bundle)

    result = predict_company_risk(x, bundle).iloc[0]
    z = calculate_altman_score(x)

    zone = classify_altman_zone(z)[0]
    alert = bool(result["Alerte"])

    st.subheader(company_name)

    a, b, c = st.columns(3)

    a.metric(
        "Estimation calibrée",
        f'{result["Probabilite_calibree"]:.2%}'
    )

    b.metric("Altman Z'-Score", f"{z.iloc[0]:.4f}")
    c.metric("Horizon étudié", "12 mois")

    if alert:
        st.warning("Alerte IA : surveillance renforcée.")
    else:
        st.info("Aucune alerte selon le seuil expérimental.")

    st.write("Zone Altman :", zone)

    unusual = check_ranges(x, scope)

    if unusual:
        st.warning(
            "Ratios inhabituels dans la population historique : "
            + ", ".join(unusual)
        )

    if statements is not None:
        st.subheader("Alertes financières indépendantes")

        alerts = financial_alerts(statements)

        for message in alerts:
            st.warning(message)

        if not alerts:
            st.write(
                "Aucun signal détecté par les règles "
                "financières simples utilisées."
            )

    with st.expander("Détail des ratios financiers"):
        table = x.T.reset_index()
        table.columns = ["Variable", "Valeur"]

        table["Indicateur"] = table["Variable"].map(label_of)

        st.dataframe(
            table,
            hide_index=True,
            use_container_width=True
        )

    if st.checkbox(
        "Afficher les explications SHAP et les investigations",
        value=False
    ):
        explain_company(x, scope)

    export = pd.DataFrame([{
        "Entreprise": company_name,
        "Modele": bundle["model_name"],
        "Score_brut": result["Score_brut"],
        "Estimation_calibree": result["Probabilite_calibree"],
        "Alerte": int(alert),
        "Altman_Z": z.iloc[0],
        "Zone_Altman": zone,
        "Validation_externe": False
    }])

    download_csv(export, "FinSentinel_Diagnostic.csv")


st.sidebar.markdown("## 🛡️ FinSentinel AI")
st.sidebar.caption("CORPORATE FINANCIAL INTELLIGENCE")
st.sidebar.divider()

page = st.sidebar.radio(
    "ESPACE DE TRAVAIL",
    [
        "Accueil",
        "Diagnostic individuel",
        "Stress Testing",
        "Portfolio Monitor",
        "Model Laboratory",
        "Méthodologie"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Version 0.9 — Research Edition")
st.sidebar.caption("Aide à la décision financière")


# PAGE 1 : ACCUEIL

if page == "Accueil":

    hero(
        "Financial Risk Intelligence",
        "Anticiper la défaillance. Comprendre les signaux. "
        "Améliorer la décision financière."
    )

    benchmark = report_table("Benchmark_final")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Observations historiques", "5 850")
    c2.metric("Core Engine", "14 ratios")
    c3.metric("Advanced Engine", "64 ratios")

    if benchmark is not None:
        best = benchmark["ROC_AUC"].max()
        c4.metric("Meilleure ROC-AUC", f"{best:.2%}")
    else:
        c4.metric("Horizon", "12 mois")

    st.subheader("Finance traditionnelle vs Machine Learning")

    if benchmark is not None:

        fig = px.bar(
            benchmark,
            x="Modele",
            y=["ROC_AUC", "Average_Precision"],
            barmode="group",
            color_discrete_sequence=[TEAL, BLUE]
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    st.subheader("Votre espace d'analyse financière")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.info(
            "DIAGNOSTIC\n\n"
            "Analysez une entreprise à partir de ses comptes."
        )

    with c2:
        st.info(
            "STRESS TESTING\n\n"
            "Simulez des crises commerciales et financières."
        )

    with c3:
        st.info(
            "PORTFOLIO MONITOR\n\n"
            "Identifiez les dossiers à examiner en priorité."
        )

    notice()


# PAGE 2 : DIAGNOSTIC

elif page == "Diagnostic individuel":

    hero(
        "Company Diagnosis",
        "Analyse financière, scoring prédictif et intelligence explicable."
    )

    mode = st.radio(
        "Mode de saisie",
        ["États financiers", "Ratios directs"],
        horizontal=True
    )

    if mode == "États financiers":

        field_labels = {
            "sales": "Chiffre d'affaires N",
            "previous_sales": "Chiffre d'affaires N-1",
            "variable_costs": "Charges variables",
            "fixed_costs": "Charges fixes",
            "depreciation": "Amortissements",
            "other_ebit": "Autres résultats hors intérêts et impôts",
            "interest": "Charges d'intérêts",
            "tax_rate": "Taux d'impôt (décimal)",
            "fixed_assets": "Immobilisations",
            "inventory": "Stocks",
            "receivables": "Créances clients",
            "other_current_assets": "Autres actifs courants",
            "cash": "Trésorerie",
            "equity": "Capitaux propres",
            "retained_earnings": "Bénéfices accumulés",
            "short_liabilities": "Passif courant",
            "long_liabilities": "Passif à long terme"
        }

        with st.form("financial_form"):

            name = st.text_input(
                "Nom de l'entreprise",
                "Atlas Industries — Démo"
            )

            st.caption(
                "Montants dans une même unité, par exemple MDH. "
                "Les valeurs préchargées sont fictives."
            )

            values = {}
            columns = st.columns(3)

            for i, (field, value) in enumerate(ATLAS.items()):

                with columns[i % 3]:

                    values[field] = st.number_input(
                        field_labels.get(field, field),
                        value=float(value),
                        step=.01 if field == "tax_rate" else 1.0,
                        format="%.4f"
                    )

            submitted = st.form_submit_button(
                "Lancer le diagnostic",
                type="primary"
            )

        if submitted:
            st.session_state.pop("diagnosis", None)

            try:
                x = calculate_core_ratios(values)

                st.session_state["financial_base"] = values
                st.session_state["financial_name"] = name

                st.session_state["diagnosis"] = (
                    x, "Core", name, values
                )

            except Exception as error:
                st.error(str(error))

    else:

        scope = st.selectbox(
            "Moteur prédictif",
            ["Core", "Advanced"]
        )

        bundle = get_bundle(scope)

        with st.form("ratio_form"):

            name = st.text_input(
                "Nom de l'entreprise",
                "Entreprise à analyser"
            )

            st.caption(
                "Saisis les ratios selon les définitions UCI. "
                "Exemple : 6 % = 0,06 et non 6."
            )

            template = pd.DataFrame({
                "Variable": bundle["features"],
                "Indicateur": [
                    label_of(c) for c in bundle["features"]
                ],
                "Valeur": [
                    np.nan for c in bundle["features"]
                ]
            })

            if scope == "Core":
                atlas_ratios = calculate_core_ratios(ATLAS)
                template["Valeur"] = [
                    atlas_ratios.iloc[0][c]
                    for c in bundle["features"]
                ]

            edited = st.data_editor(
                template,
                disabled=["Variable", "Indicateur"],
                hide_index=True,
                use_container_width=True
            )

            submitted = st.form_submit_button(
                "Analyser les ratios",
                type="primary"
            )

        if submitted:
            st.session_state.pop("diagnosis", None)

            try:
                x = edited.set_index("Variable")[
                    "Valeur"
                ].to_frame().T

                x = validate_ratios(x, bundle)

                st.session_state["diagnosis"] = (
                    x, scope, name, None
                )

            except Exception as error:
                st.error(str(error))

    if "diagnosis" in st.session_state:

        try:
            show_diagnosis(*st.session_state["diagnosis"])
        except Exception as error:
            st.error(str(error))

    notice()


# PAGE 3 : STRESS TESTING

elif page == "Stress Testing":

    hero(
        "Financial Stress Testing",
        "Mesurez la résilience de l'entreprise face aux chocs."
    )

    options = ["Atlas Industries — Démo"]

    if "financial_base" in st.session_state:
        options.append("Dernière entreprise analysée")

    selected = st.selectbox("Entreprise", options)

    base = (
        ATLAS
        if selected == options[0]
        else st.session_state["financial_base"]
    )

    preset = st.selectbox(
        "Scénario financier",
        list(SCENARIOS.keys())
    )

    default = SCENARIOS[preset]

    with st.form("stress_form"):

        c1, c2 = st.columns(2)

        with c1:

            sales = st.slider(
                "Variation des ventes (%)",
                -90, 100,
                int(default.get("sales_change", 0) * 100),
                key=f"{preset}_sales"
            )

            inflation = st.slider(
                "Inflation des coûts variables (%)",
                -90, 100,
                int(default.get("variable_cost_inflation", 0)*100),
                key=f"{preset}_inflation"
            )

            fixed = st.slider(
                "Variation des charges fixes (%)",
                -90, 100,
                int(default.get("fixed_cost_change", 0)*100),
                key=f"{preset}_fixed"
            )

            delay = st.slider(
                "Variation du délai client (jours)",
                -90, 180,
                int(default.get("customer_delay_days", 0)),
                key=f"{preset}_delay"
            )

            inventory = st.slider(
                "Variation des stocks (%)",
                -90, 100,
                int(default.get("inventory_change", 0)*100),
                key=f"{preset}_inventory"
            )

        with c2:

            short = st.number_input(
                "Nouveau financement à court terme",
                value=float(default.get("new_short_funding", 0)),
                key=f"{preset}_short"
            )

            long = st.number_input(
                "Nouveau financement à long terme",
                value=float(default.get("new_long_funding", 0)),
                key=f"{preset}_long"
            )

            interest = st.number_input(
                "Variation des intérêts",
                value=float(default.get("interest_change", 0)),
                key=f"{preset}_interest"
            )

            debt = st.number_input(
                "Reclassement de dette LT vers CT",
                min_value=0.0,
                value=float(default.get("debt_reclassification", 0)),
                key=f"{preset}_debt"
            )

        run = st.form_submit_button(
            "Simuler le scénario",
            type="primary"
        )

    if run:

        shocks = {
            "sales_change": sales / 100,
            "variable_cost_inflation": inflation / 100,
            "fixed_cost_change": fixed / 100,
            "customer_delay_days": delay,
            "inventory_change": inventory / 100,
            "new_short_funding": short,
            "new_long_funding": long,
            "interest_change": interest,
            "debt_reclassification": debt
        }

        try:

            bundle = get_bundle("Core")
            ranges = get_ranges("Core")

            initial, _ = evaluate_scenario(
                "Initial", base, {}, bundle, ranges
            )

            stressed, ratios = evaluate_scenario(
                "Sous stress", base, shocks, bundle, ranges
            )

            st.subheader("Impact financier")

            a, b, c = st.columns(3)

            a.metric(
                "Chiffre d'affaires",
                f'{stressed["Chiffre_affaires"]:.2f}',
                f'{stressed["Chiffre_affaires"]-initial["Chiffre_affaires"]:+.2f}'
            )

            b.metric(
                "Résultat net",
                f'{stressed["Resultat_net"]:.2f}',
                f'{stressed["Resultat_net"]-initial["Resultat_net"]:+.2f}'
            )

            c.metric(
                "Trésorerie théorique",
                f'{stressed["Tresorerie_residuelle_theorique"]:.2f}'
            )

            st.subheader("Impact sur le risque estimé")

            if ratios is None:

                st.error(
                    f'{stressed["Statut"]} — '
                    f'Besoin de financement : '
                    f'{stressed["Besoin_financement"]:.2f}'
                )

                st.write("Prédiction IA suspendue.")

            else:

                p0 = initial["Probabilite_calibree"]
                p1 = stressed["Probabilite_calibree"]

                a, b, c = st.columns(3)

                a.metric("Risque initial", f"{p0:.2%}")
                b.metric("Risque sous stress", f"{p1:.2%}")
                c.metric(
                    "Variation",
                    f"{(p1-p0)*100:+.2f} pts"
                )

                a, b = st.columns(2)

                a.metric(
                    "Altman initial",
                    f'{initial["Altman_Z"]:.3f}'
                )

                b.metric(
                    "Altman sous stress",
                    f'{stressed["Altman_Z"]:.3f}'
                )

                if stressed["Ratios_hors_reference"] > 0:
                    st.warning(
                        "Ratios hors référence : "
                        + stressed["Variables_hors_reference"]
                    )

                simulation = apply_stress(base, **shocks)

                for message in financial_alerts(
                    simulation["inputs"]
                ):
                    st.warning(message)

            comparison = pd.DataFrame([initial, stressed])

            fig = px.bar(
                comparison,
                x="Scenario",
                y=[
                    "Resultat_net",
                    "Capitaux_propres",
                    "Tresorerie_residuelle_theorique"
                ],
                barmode="group",
                color_discrete_sequence=[TEAL, BLUE, RED]
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

            st.dataframe(
                comparison,
                use_container_width=True
            )

            download_csv(
                comparison,
                "FinSentinel_Stress_Report.csv"
            )

        except Exception as error:
            st.error(str(error))

    st.caption(
        "Scénarios hypothétiques du même exercice. "
        "Les variations du score ne sont pas des effets causaux."
    )

    notice()


# PAGE 4 : PORTFOLIO

elif page == "Portfolio Monitor":

    hero(
        "Portfolio Risk Monitor",
        "Priorisez les entreprises nécessitant une investigation."
    )

    scope = st.selectbox(
        "Modèle",
        ["Core", "Advanced"]
    )

    bundle = get_bundle(scope)

    capacity = st.slider(
        "Capacité de surveillance (%)",
        5, 100, 20
    )

    template = pd.DataFrame(
        columns=["Entreprise"] + bundle["features"]
    )

    st.download_button(
        "Télécharger le modèle CSV",
        template.to_csv(index=False),
        file_name=f"FinSentinel_{scope}_Template.csv"
    )

    uploaded = st.file_uploader(
        "Importer un portefeuille de ratios",
        type=["csv", "xlsx"]
    )

    if uploaded:

        try:

            data = (
                pd.read_csv(uploaded)
                if uploaded.name.endswith(".csv")
                else pd.read_excel(uploaded)
            )

            if data.empty:
                raise ValueError("Le portefeuille est vide.")

            x = validate_ratios(data, bundle)

            result = predict_company_risk(
                x, bundle
            ).reset_index(drop=True)

            result.insert(
                0, "Entreprise",
                data["Entreprise"].astype(str).to_numpy()
                if "Entreprise" in data.columns
                else [f"Entreprise {i+1}" for i in range(len(data))]
            )

            result = result.sort_values(
                "Score_brut",
                ascending=False,
                kind="stable"
            ).reset_index(drop=True)

            k = int(np.floor(len(result) * capacity / 100))

            result["Prioritaire"] = np.arange(len(result)) < k

            a, b, c = st.columns(3)

            a.metric("Entreprises analysées", len(result))
            b.metric("Dossiers prioritaires", k)
            c.metric(
                "Alertes au seuil fixe",
                int(result["Alerte"].sum())
            )

            fig = px.bar(
                result.head(25),
                x="Entreprise",
                y="Probabilite_calibree",
                color="Prioritaire",
                color_discrete_map={True:RED, False:TEAL}
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

            st.dataframe(
                result,
                hide_index=True,
                use_container_width=True
            )

            download_csv(
                result,
                "FinSentinel_Portfolio_Report.csv"
            )

        except Exception as error:
            st.error(str(error))

    notice()


# PAGE 5 : MODEL LABORATORY

elif page == "Model Laboratory":

    hero(
        "Scientific Model Laboratory",
        "Performances, calibration et validation statistique."
    )

    reports = {
        "Benchmark_final": "Performance prédictive finale",
        "Calibration_test": "Calibration probabiliste",
        "Capacite_20pct_test": "Valeur managériale",
        "Intervalles_confiance": "Intervalles de confiance",
        "Importance_globale": "Importance des variables SHAP",
        "Familles_financieres": "Dimensions financières",
        "Dependance_manquants": "Influence des données manquantes",
        "Sensibilite_manquants": "Audit de robustesse",
        "Resultats_scenarios": "Scénarios financiers historiques"
    }

    for key, title in reports.items():

        table = report_table(key)

        if table is not None:

            with st.expander(
                title,
                expanded=(key == "Benchmark_final")
            ):

                st.dataframe(
                    table,
                    use_container_width=True,
                    hide_index=True
                )

    notice()


# PAGE 6 : METHODOLOGIE

else:

    hero(
        "Research & Methodology",
        "De la donnée financière à la décision."
    )

    st.subheader("Problématique")

    st.write(
        "Dans quelle mesure l'intelligence artificielle "
        "permet-elle d'anticiper la défaillance des entreprises "
        "à partir de leurs indicateurs financiers ?"
    )

    st.subheader("Notre démarche scientifique")

    st.markdown("""
    1. Acquisition et audit des données UCI.
    2. Analyse exploratoire financière.
    3. Construction du Z'-Score d'Altman.
    4. Comparaison de cinq familles d'algorithmes.
    5. Validation croisée et optimisation.
    6. Calibration et test final réservé.
    7. Intelligence artificielle explicable avec SHAP.
    8. Simulation financière et stress testing.
    """)

    st.subheader("Limites et précautions")

    st.warning(
        "Les modèles sont entraînés sur une population "
        "historique polonaise. Les performances ne peuvent "
        "pas être transposées directement aux entreprises marocaines."
    )

    st.write(
        "Le modèle présente une dépendance aux données "
        "manquantes. Les diagnostics opérationnels exigent "
        "donc des ratios complets."
    )

    st.write(
        "Les scénarios ne sont pas des prévisions causales "
        "et les économies financières sont simulées."
    )

    st.markdown("""
    ### Sources

    - [UCI Polish Companies Bankruptcy Data](https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data)
    - [Altman — Corporate Bankruptcy Prediction](https://doi.org/10.1111/j.1540-6261.1968.tb00843.x)
    - [Scikit-learn](https://scikit-learn.org/)
    - [SHAP](https://shap.readthedocs.io/)
    """)

st.divider()

st.caption(
    "FinSentinel AI © 2026 | Financial Early Warning System "
    "| Academic Research Edition"
)
