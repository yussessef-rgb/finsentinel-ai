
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
from studio_engine import UNITS, financial_template, read_financial_template, compare_scenarios, sensitivity_grid

st.set_page_config(
    page_title="FinSentinel AI",
    page_icon="🛡️",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
MODELS = ROOT / "models"

TEAL = "#087F74"
RED = "#C74444"
BLUE = "#7294BD"

st.markdown("""
<style>
.stApp {background:#F4F7FB;color:#14263C;}
[data-testid="stHeader"] {background:rgba(244,247,251,.92);}
.block-container {max-width:1440px;padding:2.4rem 2.5rem 3rem;}
[data-testid="stSidebar"] {background:#102338;border-right:1px solid #223C52;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {color:#B7C9DB;}
[data-testid="stSidebar"] button {justify-content:flex-start;border:1px solid transparent;background:transparent;color:#DCE8F4;border-radius:8px;min-height:43px;}
[data-testid="stSidebar"] button p {color:inherit!important;}
[data-testid="stSidebar"] button[kind="primary"] {background:#194D51;color:#A4F6E5;border:1px solid #27706D;}
[data-testid="stSidebar"] button:hover {background:#254159;color:#FFFFFF;}
[data-testid="stSidebar"] hr {border-color:#345069;}
.fs-brand {display:flex;align-items:center;gap:12px;margin:8px 0 22px;}
.fs-mark {background:#164D50;color:#91F1DE;border-radius:12px;padding:9px;display:flex;}
.fs-brand strong {font-size:20px;color:#FFFFFF;letter-spacing:-.6px;}
.fs-brand small {display:block;color:#9EB4C9;font-size:10px;letter-spacing:1.6px;}
.fs-kicker {font-size:11px;letter-spacing:1.8px;font-weight:700;color:#087F74;margin-bottom:5px;}
.hero {background:linear-gradient(116deg,#102B42 0%,#125256 100%);border:1px solid #1D5961;padding:26px 32px;border-radius:18px;margin-bottom:18px;color:#E0EEF3;position:relative;overflow:hidden;}
.hero:after {content:"";position:absolute;right:-45px;top:-90px;width:290px;height:290px;border:1px solid #FFFFFF20;border-radius:50%;box-shadow:0 0 0 32px #FFFFFF08,0 0 0 65px #FFFFFF06;pointer-events:none;}
.hero h1 {font-size:clamp(1.65rem,3vw,2.55rem);line-height:1.12;color:white;margin:8px 0 10px;padding:0;max-width:85%;}
.hero p {color:#CEE3E8;margin:0;max-width:80%;font-size:.98rem;line-height:1.5;}
.eyebrow {color:#81E7D2;font-size:11px;letter-spacing:2px;font-weight:700;}
[data-testid="stMetric"] {background:white;border:1px solid #E0E7EF;padding:17px 18px;border-radius:13px;box-shadow:0 3px 12px #10233806;}
[data-testid="stMetricValue"] {color:#122B43;font-weight:700;font-size:clamp(1.35rem,2.25vw,2rem);}
[data-testid="stMetricLabel"] p {color:#52677D;font-size:.85rem;}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:14px;}
[data-testid="stForm"] {background:#FFFFFF;border:1px solid #DCE5EF;border-radius:14px;padding:20px;}
.stButton > button,.stDownloadButton > button {border-radius:9px;font-weight:600;min-height:40px;}
h1,h2,h3 {letter-spacing:-.55px;}
[data-testid="stPlotlyChart"] {border:1px solid #E0E7EF;background:white;border-radius:12px;padding:6px;}
.fs-module-title {font-weight:700;color:#14263C;font-size:1.05rem;margin-bottom:4px;}
.fs-module-copy {color:#52677D;font-size:.86rem;line-height:1.45;min-height:3.2em;margin-bottom:8px;}
@media(max-width:800px) {.block-container {padding:1.3rem 1rem 2rem;}.hero {padding:20px;}.hero h1,.hero p{max-width:100%;}}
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
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#40566F",
        margin=dict(l=24, r=24, t=38, b=24),
        legend_title_text="",
        hoverlabel=dict(bgcolor="white", font_color="#14263C")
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


def explain_company(x, scope, render=True):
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
            "Indicateur": ("Indicateur de disponibilité — " if feature.startswith("missingindicator_") else "") + label_of(variable),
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
    details.attrs["reference_shap"] = float(explanation.base_values[0])
    if not render:
        return details

    top = details.nlargest(12, "Impact").sort_values("Contribution_points").copy()
    top["Effet sur le score"] = np.where(top["Contribution_points"] > 0, "Aggravant", "Protecteur")

    fig = px.bar(
        top,
        x="Contribution_points",
        y="Indicateur",
        orientation="h",
        color="Effet sur le score",
        labels={"Contribution_points":"Contribution au score brut (points de %)", "Indicateur":""},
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
        f"Référence SHAP : {float(explanation.base_values[0]):.2%} du score brut. "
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


def show_diagnosis(x, scope, company_name, statements=None, unit="Unité de saisie"):
    bundle = get_bundle(scope)
    x = validate_ratios(x, bundle)

    result = predict_company_risk(x, bundle).iloc[0]
    z = calculate_altman_score(x)

    zone = classify_altman_zone(z)[0]
    alert = bool(result["Alerte"])

    st.subheader(company_name)

    p = float(result["Probabilite_calibree"])
    threshold = float(bundle["decision_threshold"])
    epsilon = float(bundle["epsilon"])
    clipped = np.clip(threshold, epsilon, 1-epsilon)
    calibrated_threshold = float(bundle["calibrator"].predict_proba(
        [[np.log(clipped/(1-clipped))]])[0, 1])
    a, b = st.columns([1.15, 1])
    with a:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=p*100,
            number={"suffix":" %", "valueformat":".2f", "font":{"color":RED if alert else TEAL}},
            title={"text":"Estimation calibrée · 12 mois", "font":{"size":16}},
            gauge={"axis":{"range":[0,100]}, "bar":{"color":RED if alert else TEAL},
                   "bgcolor":"#EDF2F7", "borderwidth":0,
                   "threshold":{"line":{"color":"#B7791F","width":3},"thickness":.85,"value":calibrated_threshold*100}}
        ))
        gauge.update_layout(height=280)
        st.plotly_chart(style_chart(gauge), use_container_width=True)
        st.caption(f"Trait ambre : seuil calibré indicatif de {calibrated_threshold:.2%}.")
    with b:
        st.metric("Altman Z'-Score", f"{z.iloc[0]:.4f}")
        st.metric("Score brut du modèle", f'{result["Score_brut"]:.2%}')
        st.caption(f'{bundle["model_name"]} · {len(bundle["features"])} ratios complets')
    if statements is not None:
        f = financial_statements(statements)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Résultat net", f'{f["net_income"]:.2f}')
        c2.metric("Trésorerie", f'{f["cash"]:.2f}')
        c3.metric("Liquidité générale", f'{x["Attr4"].iloc[0]:.2f}×')
        c4.metric("Endettement", f'{x["Attr2"].iloc[0]:.1%}')
        st.caption(f"Montants en {unit} ; ratios sans unité.")

    if alert:
        st.warning("Alerte IA : surveillance renforcée.")
    else:
        st.info("Aucune alerte selon le seuil expérimental.")

    st.write("Zone Altman :", zone)
    st.caption("L’absence d’alerte ne signifie pas absence de risque. Les probabilités sont expérimentales.")

    unusual = check_ranges(x, scope)

    if unusual:
        st.warning(
            "Ratios inhabituels dans la population historique : "
            + ", ".join(unusual)
        )

    st.markdown("### Synthèse des signaux de surveillance")
    signals = [
        {"Signal":"Machine Learning", "Constat":"Alerte au seuil expérimental" if alert else "Pas d’alerte au seuil"},
        {"Signal":"Altman", "Constat":str(zone)},
        {"Signal":"Référence historique", "Constat":f"{len(unusual)} ratio(s) hors P01–P99"},
    ]
    if statements is not None:
        f = financial_statements(statements)
        signals += [
            {"Signal":"Rentabilité", "Constat":"Résultat net négatif" if f["net_income"] < 0 else "Pas de perte nette"},
            {"Signal":"Liquidité", "Constat":"Fonds de roulement net négatif" if f["working_capital"] < 0 else "Fonds de roulement net non négatif"},
            {"Signal":"Solvabilité", "Constat":"Capitaux propres non positifs" if f["equity"] <= 0 else "Capitaux propres positifs"},
            {"Signal":"Trésorerie", "Constat":"Sous 20 % du passif courant" if f["short_liabilities"] > 0 and f["cash"]/f["short_liabilities"] < .2 else "Pas d’alerte au seuil indicatif"}
        ]
    else:
        signals.append({"Signal":"Trésorerie et postes comptables", "Constat":"Non évalués en mode ratios directs"})
    st.dataframe(pd.DataFrame(signals), hide_index=True, use_container_width=True)
    st.caption("Signaux distincts : aucun score composite n’est inventé. Le seuil de trésorerie de 20 % est indicatif.")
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

    details = None
    if st.checkbox(
        "Afficher les explications SHAP et les investigations",
        value=False
    ):
        details = explain_company(x, scope)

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

    st.markdown("### Exporter le diagnostic")
    st.caption("Le rapport rassemble les résultats de cette analyse et les explications du modèle, sans transmission à un service externe.")
    if st.checkbox("Préparer le rapport PDF professionnel", key="prepare_pdf"):
        try:
            from report_engine import build_diagnostic_pdf
            from financial_action_engine import generate_investigation_plan
            if details is None:
                details = explain_company(x, scope, render=False)
            actions = generate_investigation_plan(details)
            pdf = build_diagnostic_pdf(
                company=company_name, model=bundle["model_name"],
                raw_score=float(result["Score_brut"]), probability=p,
                alert=alert, altman=float(z.iloc[0]), zone=zone,
                ratios=table, details=details, actions=actions,
                reference_shap=details.attrs["reference_shap"],
                financials=financial_statements(statements) if statements is not None else None,
                financial_alerts=financial_alerts(statements) if statements is not None else [],
                unusual=unusual, unit=unit
            )
            st.download_button("Télécharger le rapport PDF", data=pdf,
                file_name="FinSentinel_Diagnostic.pdf", mime="application/pdf",
                type="primary", key="download_pdf")
        except Exception as error:
            st.error("Impossible de générer le rapport : " + str(error))
    download_csv(export, "FinSentinel_Diagnostic.csv")


PAGES = [
    ("Accueil", "01   Vue d'ensemble"),
    ("Diagnostic individuel", "02   Diagnostic entreprise"),
    ("Stress Testing", "03   Simulations"),
    ("Portfolio Monitor", "04   Portefeuille"),
    ("Model Laboratory", "05   Laboratoire IA"),
    ("Méthodologie", "06   Méthodologie"),
    ("Démonstration", "07   Mode soutenance")
]

def navigate(destination):
    st.session_state["fs_page"] = destination

if "fs_page" not in st.session_state:
    st.session_state["fs_page"] = "Accueil"

with st.sidebar:
    st.markdown("""
    <div class="fs-brand">
      <div class="fs-mark"><svg width="30" height="32" viewBox="0 0 32 34" fill="none" xmlns="http://www.w3.org/2000/svg"><path d="M16 2L29 7V17C29 24 23 29 16 32C9 29 3 24 3 17V7L16 2Z" stroke="currentColor" stroke-width="2"/><path d="M8 19L13 14L17 18L24 10" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg></div>
      <div><strong>FinSentinel</strong><small>RISK INTELLIGENCE</small></div>
    </div>
    """, unsafe_allow_html=True)
    st.caption("ESPACE DE TRAVAIL")
    for destination, title in PAGES:
        st.button(title, key="nav_" + destination,
                  type="primary" if st.session_state["fs_page"] == destination else "secondary",
                  use_container_width=True, on_click=navigate, args=(destination,))
    st.divider()
    st.caption("RESEARCH EDITION · 1.0 STUDIO")
    st.caption("Prototype académique · Validation interne")

page = st.session_state["fs_page"]

# PAGE 1 : ACCUEIL

if page == "Accueil":
    st.markdown('<div class="fs-kicker">ESPACE DE TRAVAIL / VUE D’ENSEMBLE</div>', unsafe_allow_html=True)
    hero("Anticiper aujourd’hui. Décider demain.",
         "Analyse de la défaillance, intelligence explicable et simulation financière, réunies dans un même espace.")
    a, b, c = st.columns([1.2, 1.2, 2])
    a.button("Nouvelle analyse", type="primary", use_container_width=True, on_click=navigate, args=("Diagnostic individuel",))
    b.button("Simuler un scénario", use_container_width=True, on_click=navigate, args=("Stress Testing",))
    c.caption("Horizon de prédiction : 12 mois · Prototype de recherche")

    benchmark = report_table("Benchmark_final")
    capacity_table = report_table("Capacite_20pct_test")
    advanced = None
    if benchmark is not None:
        advanced = benchmark.loc[benchmark["Modele"] == SCOPES["Advanced"]]
    best_text = f'{advanced["ROC_AUC"].iloc[0]:.2%}' if advanced is not None and not advanced.empty else "—"
    recall_text, saving_text = "—", "—"
    if capacity_table is not None:
        adv = capacity_table.loc[capacity_table["Modele"] == SCOPES["Advanced"]]
        alt = capacity_table.loc[capacity_table["Modele"] == "Altman Z-prime"]
        if not adv.empty and not alt.empty:
            recall_text = f'{adv["Recall"].iloc[0]:.2%}'
            if alt["Cout_simule_DH"].iloc[0] > 0:
                saving_text = f'{1-adv["Cout_simule_DH"].iloc[0]/alt["Cout_simule_DH"].iloc[0]:.2%}'

    st.markdown("### Performance scientifique")
    st.caption("Test historique réservé · Advanced XGBoost · Résultats non extrapolables automatiquement au Maroc")
    cols = st.columns(4)
    cols[0].metric("ROC-AUC", best_text)
    cols[1].metric("Détection · Top 20 %", recall_text)
    cols[2].metric("Réduction du coût simulé", saving_text)
    cols[3].metric("Observations nettoyées", "5 850")

    left, right = st.columns([1.65, 1])
    with left:
        st.markdown("#### Comparaison des modèles")
        if benchmark is not None:
            frame = benchmark.loc[benchmark["Modele"].isin(["Altman Z-prime", SCOPES["Core"], SCOPES["Advanced"]])].copy()
            frame["Modele"] = frame["Modele"].replace({"Altman Z-prime":"Altman", SCOPES["Core"]:"Core RF", SCOPES["Advanced"]:"Advanced XGB"})
            fig = px.bar(frame, x="Modele", y=["ROC_AUC","Average_Precision"], barmode="group", color_discrete_sequence=[TEAL, BLUE], labels={"value":"Performance","variable":"Indicateur","Modele":""})
            fig.for_each_trace(lambda t: t.update(name={"ROC_AUC":"ROC-AUC","Average_Precision":"Average Precision"}.get(t.name,t.name)))
            fig.update_yaxes(range=[0,1.05], tickformat=".0%")
            fig.update_layout(height=330, legend=dict(orientation="h",y=1.12,x=0))
            st.plotly_chart(style_chart(fig), use_container_width=True)
    with right:
        st.markdown("#### Deux moteurs, un objectif")
        with st.container(border=True):
            st.markdown("**CORE / Random Forest**")
            st.metric("Indicateurs requis", "14")
            st.caption("Analyse à partir des états financiers, simulation et suivi.")
        with st.container(border=True):
            st.markdown("**ADVANCED / XGBoost**")
            st.metric("Indicateurs requis", "64")
            st.caption("Analyse approfondie à partir de ratios complets.")

    st.markdown("### Outils d’analyse")
    modules = [
        ("Diagnostic individuel","Diagnostic financier","Calculez les ratios, comparez Altman et expliquez les prédictions avec SHAP."),
        ("Stress Testing","Simulations financières","Testez les chocs sur les ventes, les coûts et la trésorerie."),
        ("Portfolio Monitor","Surveillance du portefeuille","Classez les dossiers selon la capacité de surveillance.")
    ]
    for col, (destination,title,copy) in zip(st.columns(3),modules):
        with col:
            with st.container(border=True):
                st.markdown(f'<div class="fs-module-title">{title}</div><div class="fs-module-copy">{copy}</div>', unsafe_allow_html=True)
                st.button("Ouvrir le module", key="open_"+destination, use_container_width=True, on_click=navigate, args=(destination,))
    notice()


# PAGE 2 : DIAGNOSTIC

elif page == "Diagnostic individuel":

    hero(
        "Company Diagnosis",
        "Analyse financière, scoring prédictif et intelligence explicable."
    )

    mode = st.radio(
        "Mode de saisie",
        ["États financiers", "Importer Excel", "Ratios directs"],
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

            unit = st.selectbox("Unité monétaire commune", UNITS, index=2)
            values = {}
            groups = [
                ("Compte de résultat", ["sales","previous_sales","variable_costs","fixed_costs","depreciation","other_ebit","interest","tax_rate"]),
                ("Actif du bilan", ["fixed_assets","inventory","receivables","other_current_assets","cash"]),
                ("Financement et capitaux propres", ["equity","retained_earnings","short_liabilities","long_liabilities"])
            ]
            for title, fields in groups:
                with st.expander(title, expanded=(title == "Compte de résultat")):
                    columns = st.columns(3)
                    for i, field in enumerate(fields):
                        with columns[i % 3]:
                            values[field] = st.number_input(
                                field_labels[field], value=float(ATLAS[field]),
                                step=.01 if field == "tax_rate" else 1.0,
                                format="%.4f", key="fin_"+field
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
                st.session_state["financial_unit"] = unit

                st.session_state["diagnosis"] = (
                    x, "Core", name, values, unit
                )

            except Exception as error:
                st.error(str(error))

    elif mode == "Importer Excel":
        st.markdown("### Importer les états financiers")
        st.caption("Télécharge le modèle, remplis la colonne Valeur, puis importe le fichier. Les codes et les montants sont vérifiés avant toute prédiction. Les formules Excel ne sont pas acceptées.")
        t1, t2 = st.columns(2)
        t1.download_button("Modèle Excel vierge", financial_template(), "FinSentinel_Modele.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        t2.download_button("Exemple Atlas Industries", financial_template(ATLAS), "FinSentinel_Atlas.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        workbook = st.file_uploader("Importer le modèle complété", type=["xlsx"], key="financial_workbook")
        if st.button("Analyser le fichier Excel", type="primary", disabled=workbook is None):
            st.session_state.pop("diagnosis", None)
            try:
                name, unit, values = read_financial_template(workbook.getvalue())
                x = calculate_core_ratios(values)
                st.session_state["financial_base"] = values
                st.session_state["financial_name"] = name
                st.session_state["financial_unit"] = unit
                st.session_state["diagnosis"] = (x, "Core", name, values, unit)
                st.success("Fichier accepté : bilan équilibré et 14 ratios calculés.")
            except Exception as error:
                st.error("Importation refusée : " + str(error))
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
            st.caption("Résultat de la dernière analyse soumise.")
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

    unit = "MDH" if selected == options[0] else st.session_state.get("financial_unit", "Unité de saisie")
    st.caption(f"Montants dans l’unité : {unit}")
    preset_options = list(SCENARIOS.keys()) if selected == options[0] else ["Personnalisé"]
    preset = st.selectbox("Scénario financier", preset_options)
    if selected != options[0]:
        st.caption("Scénario personnalisé : saisir les montants dans l’unité de votre entreprise.")
    default = SCENARIOS.get(preset, {})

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
                comparison.rename(columns={"Resultat_net":"Résultat net","Capitaux_propres":"Capitaux propres","Tresorerie_residuelle_theorique":"Trésorerie théorique"}),
                x="Scenario",
                y=["Résultat net","Capitaux propres","Trésorerie théorique"],
                labels={"Scenario":"Situation","value":"Montant (unité de saisie)","variable":"Indicateur"},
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

    st.divider()
    st.markdown("### Laboratoire de sensibilité")
    st.caption("Comparaison calculée par le modèle Core. Les scénarios prédéfinis utilisent les montants numériques d’Atlas : le comparatif standard est réservé à Atlas Industries.")
    if selected == options[0]:
        if st.button("Comparer les dix scénarios", key="compare_all"):
            with st.spinner("Calcul des scénarios…"):
                st.session_state["studio_compare"] = compare_scenarios(base, SCENARIOS, get_bundle("Core"), get_ranges("Core"))
        if "studio_compare" in st.session_state:
            comp = st.session_state["studio_compare"]
            display_comp = comp[["Scenario","Statut","Resultat_net","Tresorerie_residuelle_theorique","Besoin_financement","Probabilite_calibree","Altman_Z"]].copy()
            display_comp["Risque estimé (%)"] = display_comp.pop("Probabilite_calibree")*100
            valid = display_comp.dropna(subset=["Risque estimé (%)"])
            fig = px.bar(valid, x="Risque estimé (%)", y="Scenario", orientation="h", color_discrete_sequence=[TEAL])
            fig.update_layout(height=380)
            st.plotly_chart(style_chart(fig), use_container_width=True)
            st.dataframe(display_comp, hide_index=True, use_container_width=True)
            download_csv(comp,"FinSentinel_Comparaison_Scenarios.csv")
    signature = json.dumps(base, sort_keys=True)
    if st.button("Calculer les 42 combinaisons", key="matrix_run"):
        with st.spinner("Calcul des 42 scénarios…"):
            st.session_state["studio_grid"] = (signature, sensitivity_grid(base, get_bundle("Core"), get_ranges("Core")))
    if "studio_grid" in st.session_state and st.session_state["studio_grid"][0] == signature:
        grid = st.session_state["studio_grid"][1]
        metric = st.selectbox("Indicateur de la matrice", ["Risque estimé (%)","Résultat net","Besoin de financement"], key="grid_metric")
        matrix = grid.pivot(index="Ventes (%)",columns="Coûts variables (%)",values=metric).sort_index(ascending=False)
        fig = px.imshow(matrix, text_auto=".1f", aspect="auto", color_continuous_scale="RdYlGn" if metric=="Résultat net" else "YlOrRd", color_continuous_midpoint=0 if metric=="Résultat net" else None, labels={"color":metric})
        fig.update_layout(height=440)
        st.plotly_chart(style_chart(fig), use_container_width=True)
        st.caption("Cases vides : score indisponible. Le modèle n’est pas nécessairement monotone. Les résultats ne sont pas causaux.")
        st.dataframe(grid, hide_index=True, use_container_width=True)
        download_csv(grid,"FinSentinel_Matrice_Sensibilite.csv")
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

    demo = st.checkbox("Charger un portefeuille fictif de démonstration", value=(scope == "Core"), key="demo_"+scope, disabled=(scope != "Core"))
    if scope == "Advanced":
        st.caption("La démonstration comptable génère uniquement les 14 ratios de Core.")

    uploaded = st.file_uploader(
        "Importer un portefeuille de ratios",
        type=["csv", "xlsx"],
        disabled=demo
    )

    if demo or uploaded is not None:

        try:
            if demo:
                cases = [
                    ("Atlas Industries", {}),
                    ("Nova Industrie", {"sales_change": -.20}),
                    ("Horizon Distribution", {"variable_cost_inflation": .15}),
                    ("Cedar Manufacturing", {"customer_delay_days": 45}),
                    ("Orion Equipements", {"sales_change": -.25, "variable_cost_inflation": .15, "fixed_cost_change": .05, "customer_delay_days": 45, "inventory_change": .15, "interest_change": 3.0, "new_long_funding": 15}),
                    ("Lumen Industries", {"sales_change": .15, "variable_cost_inflation": -.05, "fixed_cost_change": -.10, "customer_delay_days": -10})
                ]
                rows = []
                for name, shocks in cases:
                    simulation = apply_stress(ATLAS, **shocks)
                    row = calculate_core_ratios(simulation["inputs"]).iloc[0].to_dict()
                    rows.append({"Entreprise":name, **row})
                data = pd.DataFrame(rows)
                st.info("Six profils fictifs dérivés de scénarios comptables d’Atlas. Les scores sont calculés par le modèle, pas inventés.")
            else:
                data = (
                    pd.read_csv(uploaded)
                    if uploaded.name.lower().endswith(".csv")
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

            st.caption("Le classement Top-K est distinct du seuil fixe. Les scores ne constituent pas des probabilités validées pour une population marocaine.")
            fig = px.bar(
                result.head(25),
                x="Entreprise",
                y="Probabilite_calibree",
                labels={"Probabilite_calibree":"Estimation calibrée","Prioritaire":"Dossier prioritaire"},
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
                use_container_width=True,
                column_config={"Probabilite_calibree":st.column_config.NumberColumn("Estimation calibrée (0–1)",format="%.4f"),"Score_brut":st.column_config.NumberColumn("Score brut (0–1)",format="%.4f")}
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


# PAGE 7 : DEMONSTRATION

elif page == "Démonstration":
    hero("FinSentinel · Démonstration", "Un parcours guidé pour présenter le projet de la donnée à la décision.")
    st.caption("Utilisez exclusivement les données fictives de démonstration pour la soutenance.")
    steps = [
        ("01","Présenter la démarche scientifique","Comparer les modèles sur le test historique.","Accueil"),
        ("02","Diagnostiquer Atlas Industries","Conserver les comptes préremplis, lancer le diagnostic puis afficher SHAP et le PDF.","Diagnostic individuel"),
        ("03","Simuler une crise commerciale","Choisir une baisse des ventes de 20 %, puis observer la trésorerie, le résultat et le risque.","Stress Testing"),
        ("04","Comparer les scénarios","Calculer la matrice de sensibilité et montrer la limite du modèle face au retard client.","Stress Testing"),
        ("05","Prioriser les dossiers","Afficher le portefeuille de six profils fictifs et modifier la capacité de surveillance.","Portfolio Monitor"),
        ("06","Conclure sur les limites","Expliquer la dépendance aux données manquantes et l’absence de validation marocaine.","Méthodologie")
    ]
    for number,title,description,destination in steps:
        with st.container(border=True):
            a,b = st.columns([3,1])
            a.markdown(f"**{number} · {title}**")
            a.caption(description)
            b.button("Ouvrir", key="demo_step_"+number, use_container_width=True, on_click=navigate, args=(destination,))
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
