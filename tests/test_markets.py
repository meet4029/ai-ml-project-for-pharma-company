import pandas as pd

from gom.markets import norm_ingredient


def test_norm_ingredient():
    s = pd.Series(["Atorvastatin  Calcium ", "ATORVASTATIN CALCIUM"])
    assert norm_ingredient(s).nunique() == 1
