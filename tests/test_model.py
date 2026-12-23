import numpy as np
import pandas as pd

from gom.features import form_category, partd_year_available
from gom.model import pick_portfolio, revenue


def test_form_category():
    assert form_category("X | TABLET;ORAL") == "oral_solid"
    assert form_category("X | INJECTABLE;INTRAVENOUS") == "injectable"
    assert form_category("X | AEROSOL, METERED;INHALATION") == "nasal_inhaled"


def test_partd_publication_lag():
    # data year Y is published ~May of Y+2
    assert partd_year_available(pd.Timestamp("2024-01-01")) == 2021
    assert partd_year_available(pd.Timestamp("2024-07-01")) == 2022


def test_revenue_formula():
    assert np.isclose(revenue(100.0, 0.5, 0.25), 100 * 3.0 * 0.85 * 0.5 * 0.25)


def test_knapsack_respects_budget():
    sel = pick_portfolio(np.array([10, 9, 8.0]), np.array([5, 4, 3.0]), budget=7)
    assert (np.array([5, 4, 3.0])[sel]).sum() <= 7
    assert sel.tolist() == [False, True, True]
