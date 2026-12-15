
import pandas as pd
import numpy as np


REQUIRED_FIELDS = [

    "sales",
    "previous_sales",
    "variable_costs",
    "fixed_costs",
    "depreciation",
    "other_ebit",
    "interest",
    "tax_rate",
    "fixed_assets",
    "inventory",
    "receivables",
    "other_current_assets",
    "cash",
    "equity",
    "retained_earnings",
    "short_liabilities",
    "long_liabilities"
]


CORE_FEATURES = [

    "Attr1", "Attr2", "Attr3", "Attr4",
    "Attr6", "Attr7", "Attr8", "Attr9",
    "Attr21", "Attr23", "Attr46", "Attr51",
    "Attr26", "Attr39"
]


def income_statement(data):

    sales = data["sales"]

    profit_on_sales = (

        sales
        - data["variable_costs"]
        - data["fixed_costs"]
        - data["depreciation"]
    )

    ebit = (
        profit_on_sales
        + data["other_ebit"]
    )

    profit_before_tax = (
        ebit - data["interest"]
    )

    tax = (
        max(profit_before_tax, 0)
        * data["tax_rate"]
    )

    net_income = profit_before_tax - tax

    return {

        "profit_on_sales": profit_on_sales,

        "ebit": ebit,

        "profit_before_tax": profit_before_tax,

        "tax": tax,

        "net_income": net_income
    }


def financial_statements(data, allow_cash_gap=False):

    missing = [
        field for field in REQUIRED_FIELDS
        if field not in data
    ]

    if missing:

        raise ValueError(
            f"Informations absentes : {missing}"
        )

    data = {
        field: float(data[field])
        for field in REQUIRED_FIELDS
    }

    if not np.isfinite(
        list(data.values())
    ).all():

        raise ValueError(
            "Les données doivent être finies"
        )

    nonnegative_fields = [

        "variable_costs",
        "fixed_costs",
        "depreciation",
        "interest",
        "fixed_assets",
        "inventory",
        "receivables",
        "other_current_assets",
        "short_liabilities",
        "long_liabilities"
    ]

    if any(
        data[field] < 0
        for field in nonnegative_fields
    ):

        raise ValueError(
            "Un poste comptable non négatif est invalide"
        )

    if data["sales"] <= 0:

        raise ValueError(
            "Le chiffre d'affaires doit être positif"
        )

    if data["previous_sales"] <= 0:

        raise ValueError(
            "Le chiffre d'affaires N-1 doit être positif"
        )

    if not 0 <= data["tax_rate"] <= 1:

        raise ValueError(
            "Taux d'imposition invalide"
        )

    if data["cash"] < 0 and not allow_cash_gap:

        raise ValueError(
            "Besoin de financement non couvert"
        )

    current_assets = (

        data["inventory"]
        + data["receivables"]
        + data["other_current_assets"]
        + data["cash"]
    )

    total_assets = (

        current_assets
        + data["fixed_assets"]
    )

    total_liabilities = (

        data["short_liabilities"]
        + data["long_liabilities"]
    )

    balance_error = (

        total_assets
        - data["equity"]
        - total_liabilities
    )

    if not np.isclose(
        balance_error, 0,
        atol=1e-7, rtol=0
    ):

        raise ValueError(

            f"Bilan déséquilibré : {balance_error}"
        )

    return {

        **data,

        **income_statement(data),

        "current_assets": current_assets,

        "total_assets": total_assets,

        "total_liabilities": total_liabilities,

        "working_capital": (

            current_assets
            - data["short_liabilities"]
        ),

        "balance_error": balance_error
    }


def calculate_core_ratios(data):

    f = financial_statements(data)

    at = f["total_assets"]
    ac = f["current_assets"]
    pc = f["short_liabilities"]
    pe = f["total_liabilities"]
    sales = f["sales"]
    rn = f["net_income"]

    if min(at, pc, pe, sales) <= 0:

        raise ValueError(
            "Dénominateur nul ou invalide"
        )

    ratios = {

        "Attr1": rn / at,

        "Attr2": pe / at,

        "Attr3": f["working_capital"] / at,

        "Attr4": ac / pc,

        "Attr6": f["retained_earnings"] / at,

        "Attr7": f["ebit"] / at,

        "Attr8": f["equity"] / pe,

        "Attr9": sales / at,

        "Attr21": sales / f["previous_sales"],

        "Attr23": rn / sales,

        "Attr46": (
            ac - f["inventory"]
        ) / pc,

        "Attr51": pc / at,

        "Attr26": (
            rn + f["depreciation"]
        ) / pe,

        "Attr39": f["profit_on_sales"] / sales
    }

    return pd.DataFrame(
        [ratios],
        columns=CORE_FEATURES
    )
