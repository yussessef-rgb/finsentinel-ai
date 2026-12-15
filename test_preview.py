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
navigate(at, "Stress Testing")
next(s for s in at.selectbox if s.label == "Scénario financier").set_value("Crise commerciale").run()
clean(at)
click(at, "Simuler le scénario")
assert any(m.label == "Risque sous stress" and "3.87" in m.value for m in at.metric)
print("PASS - Simulation de crise commerciale", flush=True)
navigate(at, "Portfolio Monitor")
assert any(m.label == "Entreprises analysées" and str(m.value) == "6" for m in at.metric)
print("PASS - Portefeuille de demonstration", flush=True)
navigate(at, "Model Laboratory")
navigate(at, "Méthodologie")
navigate(at, "Accueil")
print("PASS - Navigation des six espaces", flush=True)
print("FINSENTINEL PRO - TESTS PREVUS REUSSIS", flush=True)
