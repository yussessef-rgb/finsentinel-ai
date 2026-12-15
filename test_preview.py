"""Smoke and regression tests for the private FinSentinel preview.
Run from the repository root with Python 3.13 and requirements installed.
"""
from pathlib import Path
import compileall
import json
import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from financial_ratio_engine import calculate_core_ratios
from prediction_engine import predict_company_risk
from altman_engine import calculate_altman_score
from scenario_analysis_engine import evaluate_scenario

for path in Path(".").glob("*.py"):
    assert compileall.compile_file(str(path), quiet=1), path

config = json.loads(Path("models/final_config.json").read_text(encoding="utf-8"))
atlas = json.loads(Path("assets/atlas_base_company.json").read_text(encoding="utf-8"))
core = joblib.load(Path("models") / config["models"][config["primary_operational"]]["filename"])
ratios = calculate_core_ratios(atlas)
p = predict_company_risk(ratios, core).iloc[0]["Probabilite_calibree"]
assert np.isclose(p, .016952, atol=.0001)
assert np.isclose(calculate_altman_score(ratios).iloc[0], 2.11439, atol=.0001)
ranges = pd.read_csv("assets/FinSentinel_Core_Reference_Ranges.csv", index_col=0)
stress, _ = evaluate_scenario("Crise commerciale", atlas, {"sales_change": -.2}, core, ranges)
assert np.isclose(stress["Resultat_net"], -1.6)
assert np.isclose(stress["Tresorerie_residuelle_theorique"], 16.4)
assert np.isclose(stress["Probabilite_calibree"], .038714, atol=.0001)
gap, gap_ratios = evaluate_scenario("Liquidite", atlas, {"customer_delay_days":90}, core, ranges)
assert gap["Besoin_financement"] > 0 and gap_ratios is None
print("PASS - Regression des moteurs financiers et IA", flush=True)

def clean(at):
    assert not at.exception, str(at.exception)
    assert not at.error, str(at.error)

def navigate(at, name):
    next(b for b in at.sidebar.button if b.key == "nav_" + name).click().run()
    clean(at)
    return at

def click(at, label):
    next(b for b in at.button if b.label == label).click().run()
    clean(at)

at = AppTest.from_file("app.py", default_timeout=180).run()
clean(at)
print("PASS - Accueil", flush=True)
navigate(at, "Diagnostic individuel")
click(at, "Lancer le diagnostic")
assert any(m.label == "Altman Z'-Score" and "2.1144" in m.value for m in at.metric)
assert at.get("plotly_chart"), "Jauge absente"
next(c for c in at.checkbox if "SHAP" in c.label).check().run()
clean(at)
assert len(at.get("plotly_chart")) >= 2, "Graphique SHAP absent"
print("PASS - Diagnostic, jauge et SHAP", flush=True)
next(c for c in at.checkbox if c.key == "prepare_pdf").check().run()
clean(at)
assert any(e.proto.label == "Télécharger le rapport PDF" for e in at.get("download_button")), "Export PDF absent"
next(c for c in at.checkbox if "Afficher les explications SHAP" in c.label).uncheck().run()
clean(at)
assert any(e.proto.label == "Télécharger le rapport PDF" for e in at.get("download_button")), "PDF dépend de l'affichage SHAP"
print("PASS - Export PDF intégré au diagnostic", flush=True)

from report_engine import build_diagnostic_pdf
from explainability_engine import build_explainer, explain_financial_data
from financial_action_engine import generate_investigation_plan
from financial_ratio_engine import financial_statements

dictionary = pd.read_csv("assets/FinSentinel_Data_Dictionary.csv").set_index("Variable")
with np.load("assets/background_core.npz", allow_pickle=False) as f:
    explanation = explain_financial_data(ratios, core, build_explainer(core, f["background"]))
records = []
for j, feature in enumerate(explanation.feature_names):
    var = feature.replace("missingindicator_", "", 1)
    indicator = feature.startswith("missingindicator_")
    v = float(explanation.values[0, j])
    records.append({"Indicateur": ("Indicateur de disponibilité — " if indicator else "") + dictionary.loc[var, "Indicateur"],
                    "Variable_origine": var, "Famille": dictionary.loc[var, "Famille"],
                    "Contribution_SHAP": v, "Contribution_points": v*100,
                    "Donnee_originale_manquante": False, "Est_indicateur_manquant": indicator})
details = pd.DataFrame(records)
table = ratios.T.reset_index()
table.columns = ["Variable", "Valeur"]
table["Indicateur"] = table["Variable"].map(dictionary["Indicateur"])
pred = predict_company_risk(ratios, core).iloc[0]
arguments = dict(company="Atlas Industries — Démo", model=core["model_name"],
                 raw_score=float(pred["Score_brut"]), probability=float(pred["Probabilite_calibree"]),
                 alert=bool(pred["Alerte"]), altman=float(calculate_altman_score(ratios).iloc[0]),
                 zone="Zone grise", ratios=table, details=details,
                 actions=generate_investigation_plan(details), reference_shap=float(explanation.base_values[0]))
pdf = build_diagnostic_pdf(**arguments, financials=financial_statements(atlas), unit="MDH")
assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF") and len(pdf)>4000
Path("FinSentinel_Atlas_Demo.pdf").write_bytes(pdf)
direct_pdf = build_diagnostic_pdf(**arguments)
assert direct_pdf.startswith(b"%PDF-") and direct_pdf.rstrip().endswith(b"%%EOF")
print("PASS - Rapport PDF Atlas et mode ratios directs", flush=True)

from io import BytesIO
from openpyxl import load_workbook
from studio_engine import financial_template, read_financial_template, compare_scenarios, sensitivity_grid

xlsx = financial_template(atlas)
company, unit, values = read_financial_template(xlsx)
assert company == "Atlas Industries — Démo" and unit == "MDH"
assert values == atlas
np.testing.assert_allclose(calculate_core_ratios(values), ratios)

def reject_xlsx(content):
    try:
        read_financial_template(content)
    except ValueError:
        return
    raise AssertionError("Fichier invalide accepté")

reject_xlsx(financial_template())
for field, invalid in [("cash", atlas["cash"]+1), ("sales", "=120"), ("sales", None)]:
    wb = load_workbook(BytesIO(xlsx))
    ws = wb["Etats_financiers"]
    for row in ws.iter_rows(min_row=2):
        if row[0].value == field:
            row[2].value = invalid
    buffer = BytesIO()
    wb.save(buffer)
    reject_xlsx(buffer.getvalue())
print("PASS - Import Excel Atlas et rejet des fichiers invalides", flush=True)

scenarios = json.loads(Path("assets/stress_scenarios.json").read_text(encoding="utf-8"))
comparison = compare_scenarios(atlas, scenarios, core, ranges)
assert len(comparison) == 10
assert comparison["Probabilite_calibree"].isna().sum() >= 2
grid = sensitivity_grid(atlas, core, ranges)
assert len(grid) == 42
reference = grid[(grid["Ventes (%)"]==0)&(grid["Coûts variables (%)"]==0)].iloc[0]
assert np.isclose(reference["Risque estimé (%)"], p*100)
assert np.isclose(reference["Résultat net"], 6)
print("PASS - Dix scenarios et matrice de 42 combinaisons", flush=True)

next(r for r in at.radio if r.label == "Mode de saisie").set_value("Importer Excel").run()
clean(at)
assert any(e.proto.label == "Modèle Excel vierge" for e in at.get("download_button"))
assert any(e.proto.label == "Exemple Atlas Industries" for e in at.get("download_button"))
print("PASS - Interface import Excel", flush=True)


navigate(at, "Stress Testing")
next(s for s in at.selectbox if s.label == "Scénario financier").set_value("Crise commerciale").run()
clean(at)
click(at, "Simuler le scénario")
assert any(m.label == "Risque sous stress" and "3.87" in m.value for m in at.metric)
print("PASS - Simulation de crise commerciale", flush=True)
click(at, "Comparer les dix scénarios")
assert any(e.proto.label == "Télécharger les résultats" for e in at.get("download_button"))
click(at, "Calculer les 42 combinaisons")
assert len(at.get("plotly_chart")) >= 2
next(s for s in at.selectbox if s.label == "Indicateur de la matrice").set_value("Résultat net").run()
clean(at)
print("PASS - Laboratoire de sensibilite interactif", flush=True)

navigate(at, "Portfolio Monitor")
assert any(m.label == "Entreprises analysées" and str(m.value) == "6" for m in at.metric)
print("PASS - Portefeuille de demonstration", flush=True)
navigate(at, "Model Laboratory")
navigate(at, "Méthodologie")
navigate(at, "Démonstration")
assert any(b.key == "demo_step_02" for b in at.button)
navigate(at, "Accueil")
print("PASS - Navigation des sept espaces et mode soutenance", flush=True)
print("FINSENTINEL PRO - TESTS PREVUS REUSSIS", flush=True)
