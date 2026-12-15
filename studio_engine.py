"""Financial workbook import and scenario analytics for FinSentinel."""
from io import BytesIO
from numbers import Real
import math
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
from financial_ratio_engine import REQUIRED_FIELDS, financial_statements
from scenario_analysis_engine import evaluate_scenario

UNITS = ["MAD", "kMAD", "MDH", "EUR", "kEUR", "MEUR", "USD", "kUSD", "MUSD", "Autre unité homogène"]
FIELD_LABELS = {
    "sales":"Chiffre d'affaires N", "previous_sales":"Chiffre d'affaires N-1",
    "variable_costs":"Charges variables hors amortissements",
    "fixed_costs":"Charges fixes hors amortissements", "depreciation":"Amortissements",
    "other_ebit":"Autres résultats hors intérêts et impôts", "interest":"Charges d'intérêts",
    "tax_rate":"Taux d'impôt (0 à 1)", "fixed_assets":"Immobilisations",
    "inventory":"Stocks", "receivables":"Créances clients",
    "other_current_assets":"Autres actifs courants", "cash":"Trésorerie",
    "equity":"Capitaux propres", "retained_earnings":"Bénéfices accumulés",
    "short_liabilities":"Passif courant", "long_liabilities":"Passif à long terme"
}

def financial_template(example=None):
    wb = Workbook()
    ws = wb.active
    ws.title = "Etats_financiers"
    ws.append(["Code", "Poste", "Valeur"])
    ws.append(["company", "Nom de l'entreprise", "Atlas Industries — Démo" if example else None])
    ws.append(["unit", "Unité monétaire", "MDH" if example else None])
    for field in REQUIRED_FIELDS:
        ws.append([field, FIELD_LABELS[field], example[field] if example else None])
    for cell in ws[1]:
        cell.fill = PatternFill("solid", fgColor="102338")
        cell.font = Font(color="FFFFFF", bold=True)
    for i, width in enumerate([27, 49, 30], 1):
        ws.column_dimensions[get_column_letter(i)].width = width
    for row in ws.iter_rows(min_row=2, min_col=3, max_col=3):
        row[0].fill = PatternFill("solid", fgColor="E2F2EF")
    ws.freeze_panes = "C2"
    guide = wb.create_sheet("Instructions")
    for line in [
        "FinSentinel AI | Modèle de saisie comptable",
        "Remplir uniquement la colonne Valeur avec des nombres (pas de formules).",
        "Tous les montants doivent utiliser la même unité ; le taux d'impôt est décimal.",
        "Unités : " + ", ".join(UNITS),
        "Les charges sont saisies en positif, les autres résultats peuvent être signés.",
        "Actif = capitaux propres + passif courant + passif à long terme.",
        "Aucun champ financier ne doit manquer. Ne pas remplacer une inconnue par zéro.",
        "Prototype académique : données non confidentielles uniquement."
    ]:
        guide.append([line])
    guide.column_dimensions["A"].width = 110
    guide["A1"].font = Font(bold=True, color="087F74", size=14)
    buffer = BytesIO()
    wb.save(buffer)
    return buffer.getvalue()

def read_financial_template(data):
    if len(data) > 2_000_000:
        raise ValueError("Le modèle Excel doit faire moins de 2 Mo.")
    wb = load_workbook(BytesIO(data), read_only=True, data_only=False)
    try:
        if "Etats_financiers" not in wb.sheetnames:
            raise ValueError("Feuille Etats_financiers absente.")
        ws = wb["Etats_financiers"]
        if ws.max_row > 100 or ws.max_column > 12:
            raise ValueError("Structure Excel inattendue.")
        rows = list(ws.iter_rows(min_col=1,max_col=3))
        if not rows or tuple(c.value for c in rows[0]) != ("Code","Poste","Valeur"):
            raise ValueError("En-têtes Excel incorrects.")
        entries = {}
        allowed = set(REQUIRED_FIELDS) | {"company","unit"}
        for code, label, value in rows[1:]:
            if code.value is None and value.value is None:
                continue
            if code.value not in allowed or code.value in entries:
                raise ValueError("Code inconnu ou dupliqué : " + str(code.value))
            if value.data_type == "f":
                raise ValueError("Formules non autorisées : " + str(code.value))
            entries[code.value] = value.value
        if set(entries) != allowed:
            raise ValueError("Champs absents : " + ", ".join(sorted(allowed-set(entries))))
        name = entries.pop("company")
        unit = entries.pop("unit")
        if not isinstance(name,str) or not name.strip() or len(name)>180:
            raise ValueError("Nom d'entreprise invalide.")
        if unit not in UNITS:
            raise ValueError("Unité monétaire non reconnue.")
        for key,value in entries.items():
            if isinstance(value,bool) or not isinstance(value,Real) or not math.isfinite(value):
                raise ValueError("Montant absent ou non numérique : " + FIELD_LABELS[key])
        values = {key:float(entries[key]) for key in REQUIRED_FIELDS}
        financial_statements(values)
        return name.strip(), unit, values
    finally:
        wb.close()

def compare_scenarios(base, scenarios, bundle, ranges):
    rows = []
    for name, shocks in scenarios.items():
        try:
            result, _ = evaluate_scenario(name, base, shocks, bundle, ranges)
            rows.append(result)
        except ValueError as error:
            rows.append({"Scenario":name,"Statut":"Non calculable : "+str(error)})
    return pd.DataFrame(rows)

def sensitivity_grid(base, bundle, ranges):
    rows = []
    for sales in [-40,-30,-20,-10,0,10,20]:
        for costs in [0,5,10,15,20,25]:
            result = compare_scenarios(base, {"Sensibilité":{"sales_change":sales/100,"variable_cost_inflation":costs/100}},bundle,ranges).iloc[0]
            rows.append({"Ventes (%)":sales,"Coûts variables (%)":costs,
                         "Risque estimé (%)":result.get("Probabilite_calibree",float("nan"))*100,
                         "Résultat net":result.get("Resultat_net",float("nan")),
                         "Besoin de financement":result.get("Besoin_financement",float("nan")),
                         "Statut":result["Statut"]})
    return pd.DataFrame(rows)
