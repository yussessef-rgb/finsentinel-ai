
import numpy as np

from financial_ratio_engine import (
    financial_statements,
    income_statement
)


def apply_stress(

    base,

    sales_change=0.0,

    variable_cost_inflation=0.0,

    fixed_cost_change=0.0,

    customer_delay_days=0.0,

    inventory_change=0.0,

    new_short_funding=0.0,

    new_long_funding=0.0,

    debt_reclassification=0.0,

    interest_change=0.0
):

    initial = financial_statements(base)

    scenario = base.copy()

    parameters = [

        sales_change,
        variable_cost_inflation,
        fixed_cost_change,
        customer_delay_days,
        inventory_change,
        new_short_funding,
        new_long_funding,
        debt_reclassification,
        interest_change
    ]

    if not np.isfinite(parameters).all():

        raise ValueError("Hypothèses non finies")

    if sales_change <= -1:

        raise ValueError("Ventes simulées invalides")

    if min(
        variable_cost_inflation,
        fixed_cost_change,
        inventory_change
    ) < -1:

        raise ValueError("Variation de coûts invalide")

    if debt_reclassification < 0:

        raise ValueError("Reclassement négatif interdit")

    # 1. Chiffre d'affaires

    scenario["sales"] = (

        base["sales"]
        * (1 + sales_change)
    )

    # 2. Charges variables

    scenario["variable_costs"] = (

        base["variable_costs"]
        * (1 + sales_change)
        * (1 + variable_cost_inflation)
    )

    # 3. Charges fixes

    scenario["fixed_costs"] = (

        base["fixed_costs"]
        * (1 + fixed_cost_change)
    )

    # 4. Charges financières

    scenario["interest"] = (

        base["interest"]
        + interest_change
    )

    # 5. Créances clients

    initial_dso = (

        base["receivables"]
        / base["sales"] * 365
    )

    stressed_dso = (

        initial_dso
        + customer_delay_days
    )

    if stressed_dso < 0:

        raise ValueError("Délai client négatif")

    scenario["receivables"] = (

        scenario["sales"]
        * stressed_dso / 365
    )

    # 6. Stocks

    scenario["inventory"] = (

        base["inventory"]
        * (1 + inventory_change)
    )

    # 7. Financement et échéances

    scenario["short_liabilities"] = (

        base["short_liabilities"]

        + new_short_funding

        + debt_reclassification
    )

    scenario["long_liabilities"] = (

        base["long_liabilities"]

        + new_long_funding

        - debt_reclassification
    )

    # 8. Recalcul du résultat

    stressed_income = income_statement(
        scenario
    )

    delta_net_income = (

        stressed_income["net_income"]

        - initial["net_income"]
    )

    # 9. Capitaux propres

    scenario["retained_earnings"] = (

        base["retained_earnings"]

        + delta_net_income
    )

    scenario["equity"] = (

        base["equity"]

        + delta_net_income
    )

    # 10. Variations du BFR

    delta_receivables = (

        scenario["receivables"]

        - base["receivables"]
    )

    delta_inventory = (

        scenario["inventory"]

        - base["inventory"]
    )

    # 11. Trésorerie résiduelle

    scenario["cash"] = (

        base["cash"]

        + delta_net_income

        + new_short_funding

        + new_long_funding

        - delta_receivables

        - delta_inventory
    )

    # 12. Vérification comptable

    financial_statements(

        scenario,

        allow_cash_gap=True
    )

    funding_gap = max(
        0, -scenario["cash"]
    )

    return {

        "inputs": scenario,

        "delta_net_income": delta_net_income,

        "funding_gap": funding_gap,

        "status": (

            "Financement insuffisant"

            if funding_gap > 0

            else "Calculable"
        )
    }
