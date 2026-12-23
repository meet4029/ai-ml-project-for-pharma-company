"""Models, revenue maths and portfolio selection, shared by the notebook.

Two models, both trained only on launches whose 12-month outcome was known
before the decision date:
  A. competitors  - how many generic labelers within 12 months (Poisson)
  B. erosion      - average generic price in months 1-12 as a share of the
                    pre-launch brand price (regression on the log)

Revenue for a new entrant in the first 12 months:
    rev = market_size * US_SCALE * GENERIC_SHARE * price_ratio / (n_competitors + 1)
where market_size is brand Medicare spend. "+1" is us.
"""
import numpy as np
import pandas as pd
import pulp
import lightgbm as lgb
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

US_SCALE = 3.0        # Medicare Part D is roughly a third of US retail Rx spend
GENERIC_SHARE = 0.85  # share of molecule volume that moves to generics in year 1

NUM_FEATURES = ["log_spend", "log_claims", "log_benes", "spend_growth", "log_cost_per_claim",
                "log_brand_unit_price", "n_brand_ndc", "n_anda_approved", "n_anda_tentative",
                "yrs_since_first_anda", "brand_age_yrs", "generic_priced_before", "is_combo",
                "n_nda_holders", "n_strengths", "Opioid_Drug_Flag", "Antpsyct_Drug_Flag", "Antbtc_Drug_Flag"]
FORM_CATS = ["oral_solid", "oral_liquid", "injectable", "topical", "ophthalmic", "nasal_inhaled", "transdermal"]


def design(df):
    X = df[NUM_FEATURES].astype(float).copy()
    X["spend_growth"] = X.spend_growth.clip(-1, 3)
    for c in FORM_CATS:
        X["form_" + c] = (df.form_cat == c).astype(int)
    return X


LGB_PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=8,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  verbose=-1, random_state=7)


class CompetitorModel:
    """predicts n_comp_12m - 1 (there's always at least one generic)"""

    def __init__(self, kind="lgb"):
        self.kind = kind

    def fit(self, df):
        X, y = design(df), df.n_comp_12m - 1
        if self.kind == "lgb":
            self.m = lgb.LGBMRegressor(objective="poisson", **LGB_PARAMS).fit(X, y)
        else:
            self.m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                   PoissonRegressor(alpha=1.0, max_iter=1000)).fit(X, y)
        return self

    def predict(self, df):
        return 1 + self.m.predict(design(df))           # expected n

    def expected_share(self, df):
        """E[1 / (n + 1)] with n-1 ~ Poisson(lambda): our share of generic volume"""
        lam = np.maximum(self.predict(df) - 1, 1e-6)
        k = np.arange(0, 80)
        pmf = poisson.pmf(k[None, :], lam[:, None])
        return (pmf / (k[None, :] + 2)).sum(axis=1)


class ErosionModel:
    """predicts log(r_avg12); returns the mean ratio via lognormal correction"""

    def __init__(self, kind="lgb"):
        self.kind = kind

    def fit(self, df):
        X, y = design(df), np.log(df.r_avg12)
        if self.kind == "lgb":
            self.m = lgb.LGBMRegressor(objective="regression", **LGB_PARAMS).fit(X, y)
            self.q10 = lgb.LGBMRegressor(objective="quantile", alpha=0.1, **LGB_PARAMS).fit(X, y)
            self.q90 = lgb.LGBMRegressor(objective="quantile", alpha=0.9, **LGB_PARAMS).fit(X, y)
        else:
            self.m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10)).fit(X, y)
        resid = y - self.m.predict(X)
        self.sigma2 = float(np.var(resid))
        return self

    def predict(self, df):
        """expected (mean) ratio - what revenue maths needs; capped at the brand price"""
        return np.minimum(np.exp(self.m.predict(design(df)) + self.sigma2 / 2), 1.0)

    def predict_median(self, df):
        """typical ratio - the right point forecast when scoring absolute error"""
        return np.minimum(np.exp(self.m.predict(design(df))), 1.0)

    def interval(self, df):
        X = design(df)
        return np.exp(self.q10.predict(X)), np.exp(self.q90.predict(X))


def revenue(market_size, ratio, share):
    return market_size * US_SCALE * GENERIC_SHARE * ratio * share


def realised_revenue(df):
    """what a new entrant would actually have earned: actual size, price, competitors"""
    return revenue(df.spend_launch_m1, df.r_avg12, 1 / (df.n_comp_12m + 1))


def pick_portfolio(value, cost, budget):
    """0/1 knapsack: maximise sum(value - cost) with sum(cost) <= budget"""
    prob = pulp.LpProblem("portfolio", pulp.LpMaximize)
    x = [pulp.LpVariable(f"x{i}", cat="Binary") for i in range(len(value))]
    prob += pulp.lpSum((v - c) * xi for v, c, xi in zip(value, cost, x))
    prob += pulp.lpSum(c * xi for c, xi in zip(cost, x)) <= budget
    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    return np.array([xi.value() > 0.5 for xi in x])
