"""Generates generic_launch_opportunity.ipynb (run from the notebooks/ folder)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Generic Launch Opportunity Scoring & Price Erosion Forecasting

**Question:** a mid-size US generic manufacturer can only develop and launch a handful of products a
year. Which upcoming generic launches should it go after?

The money in a generic launch is made in the first year or so, and it depends on three things:

1. **Market size** - how much is being spent on the brand today
2. **Competition** - how many other generic companies launch at the same time
3. **Price erosion** - how far the generic price falls below the brand price

This notebook builds the whole thing from public US government data:

| Step | What happens |
|---|---|
| 1 | Load FDA approvals, Medicare Part D spending and 13 years of weekly NADAC pharmacy prices |
| 2 | Detect *actual* generic launches from prices (FDA approval ≠ launch) |
| 3 | Measure what happened in the first 12 months: # competitors and price erosion |
| 4 | Build features using only information public at the decision date |
| 5 | Model A: predict # competitors. Model B: predict price erosion |
| 6 | Turn predictions into expected first-year revenue for a new entrant |
| 7 | Backtest portfolio decisions every January 2018-2025 against simple rules |
| 8 | Score today's pipeline of not-yet-launched generics |

The pipeline code lives in `src/gom/` (`ingest`, `markets`, `launches`, `features`, `model`).
Set `RUN_PIPELINE = True` to rebuild everything from the raw downloads (~5 minutes).
""")

code(r"""
import sys, warnings, json
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from scipy.stats import spearmanr

from gom.features import build, clean
from gom.model import (CompetitorModel, ErosionModel, revenue, realised_revenue,
                       design, US_SCALE, GENERIC_SHARE, NUM_FEATURES)

pd.set_option("display.max_columns", 30, "display.width", 200, "display.float_format", "{:,.3f}".format)

FIG = ROOT / "reports" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
TAB = ROOT / "reports" / "tables"; TAB.mkdir(parents=True, exist_ok=True)

# palette (validated categorical order) + neutral inks
BLUE, ORANGE, AQUA, GRAY, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": GRAY, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "lines.linewidth": 2, "legend.frameon": False,
})

RUN_PIPELINE = False
""")

md(r"""
## 1. Data

| Source | Rows used | Role |
|---|---|---|
| FDA Drugs@FDA | every NDA (brand) and ANDA (generic) approval | who is approved, when; queued competitors |
| openFDA NDC directory | NDC → application number | links prices to FDA products |
| CMS Medicare Part D, national, 2013-2024 | ~3,500 drugs/yr | market size (brand spend, claims, patients) |
| Medicaid NADAC, weekly, Nov 2013 - Dec 2026 | ~18 M price records | real launch dates, brand & generic prices |

A **market** is an active ingredient + dosage form/route, e.g. `LURASIDONE HYDROCHLORIDE | TABLET;ORAL`.
""")

code(r"""
if RUN_PIPELINE:
    from gom import ingest, markets, launches, features
    ingest.main(); markets.main(); launches.main(); features.main()

mk = pd.read_parquet(ROOT / "data/interim/markets.parquet")
L_all = pd.read_parquet(ROOT / "data/interim/launches.parquet")
mp = pd.read_parquet(ROOT / "data/interim/nadac_monthly.parquet")
L = clean(L_all)

print(f"brand markets in FDA data:            {len(mk):,}")
print(f"  ...that have had a generic approved: {mk.first_generic.notna().sum():,}")
print(f"generic launches detected in NADAC:    {len(L_all):,}  (Mar 2014 - Nov 2026)")
print(f"  ...clean, with 12-month outcome:     {len(L):,}")
""")

md(r"""
## 2. FDA approval is not a launch

A generic can be approved years before it can be sold, usually because of a patent settlement with the
brand. So launch dates come from prices: the first month a generic NDC for the market is priced in NADAC,
with the brand already being priced beforehand.
""")

code(r"""
lag = L.merge(mk[["market", "first_generic", "brand_names"]], on="market")
lag["lag_yrs"] = (lag.launch - lag.first_generic).dt.days / 365.25

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.hist(lag.lag_yrs.clip(-0.5, 8), bins=np.arange(-0.5, 8.25, 0.25), color=BLUE, edgecolor="white", linewidth=1)
ax.set_xlabel("years from first generic approval to actual launch")
ax.set_ylabel("launches")
ax.set_title("Most generics launch within months of approval, but a long tail waits years")
med = lag.lag_yrs.median(); share2 = (lag.lag_yrs > 2).mean()
ax.annotate(f"median {med*12:.0f} months\n{share2:.0%} wait more than 2 years", xy=(0.97, 0.9),
            xycoords="axes fraction", ha="right", va="top", color=INK)
fig.savefig(FIG / "01_approval_to_launch.png"); plt.show()

ex = lag[lag.market.str.match(r"^(LURASIDONE HYDROCHLORIDE|TICAGRELOR|TADALAFIL|DASATINIB|LISDEXAMFETAMINE DIMESYLATE) \| (TABLET|CAPSULE);ORAL")]
ex[["brand_names", "first_generic", "launch", "lag_yrs", "n_comp_12m", "r_avg12"]].sort_values("launch")
""")

md(r"""
### What a crowded launch looks like: lurasidone (Latuda)
""")

code(r"""
lur = mp[(mp.market == "LURASIDONE HYDROCHLORIDE | TABLET;ORAL") & (mp.strength == "40")]
lur = lur[lur.month >= "2022-01-01"].pivot_table(index="month", columns="cls", values="price")

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(lur.index, lur["B"], color=GRAY, label="Brand (Latuda)")
ax.plot(lur.index, lur["G"], color=BLUE, label="Generic")
ax.set_yscale("log"); ax.set_yticks([0.2, 0.5, 1, 2, 5, 10, 20, 50])
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"${v:,.2f}")); ax.yaxis.set_minor_formatter(mtick.NullFormatter())
ax.set_ylabel("NADAC per 40 mg tablet (log scale)")
ax.set_title("Lurasidone 40 mg: generic price fell 99% within weeks of launch")
ax.text(lur.index[-1], lur["B"].dropna().iloc[-1] * 1.15, "Brand", color=INK, ha="right")
ax.text(lur.index[-1], lur["G"].dropna().iloc[-1] * 1.3, "Generic", color=INK, ha="right")
fig.savefig(FIG / "02_lurasidone.png"); plt.show()
""")

md(r"""
## 3. What happens after launch

For every launch we measure, over the first 12 months:

* `n_comp_12m` - distinct generic labelers priced in NADAC
* `r_avg12` - average generic price as a share of the pre-launch brand price, same strength
* `r_m1 ... r_m24` - the same ratio at single months, for erosion curves
""")

code(r"""
d = L.copy()
d["comp_group"] = pd.cut(d.n_comp_12m, [0, 2, 5, 100], labels=["1-2 generics", "3-5 generics", "6+ generics"])
curve = d.groupby("comp_group")[["r_m1", "r_m3", "r_m6", "r_m12", "r_m24"]].median().T
curve.index = [1, 3, 6, 12, 24]

fig, ax = plt.subplots(figsize=(8, 3.8))
for (g, col) in zip(curve.columns, [AQUA, BLUE, ORANGE]):
    ax.plot(curve.index, curve[g], marker="o", ms=6, color=col, label=g)
    ax.text(24.6, curve[g].iloc[-1], f"{g}  ({curve[g].iloc[-1]:.0%})", va="center", color=INK)
ax.set_xticks(curve.index); ax.set_xlim(0, 33)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1)); ax.set_ylim(0, 1.05)
ax.set_xlabel("months after generic launch"); ax.set_ylabel("generic price / brand price (median)")
ax.set_title("Price erosion depends on how many generics show up")
fig.savefig(FIG / "03_erosion_curves.png"); plt.show()

print(d.groupby("comp_group").agg(launches=("market", "size"), median_r_avg12=("r_avg12", "median")))
""")

code(r"""
f_all = pd.read_parquet(ROOT / "data/processed/features.parquet")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
ax = axes[0]
ax.scatter(f_all.n_comp_12m, f_all.r_avg12, s=36, color=BLUE, alpha=0.6, edgecolor="white", linewidth=1)
ax.set_xscale("log"); ax.yaxis.set_major_formatter(mtick.PercentFormatter(1))
ax.set_xlabel("generic competitors in first 12 months (log)"); ax.set_ylabel("avg generic price / brand price")
rho = spearmanr(f_all.n_comp_12m, f_all.r_avg12).correlation
ax.set_title(f"More competitors, lower prices (Spearman {rho:.2f})")

ax = axes[1]
g = f_all.assign(q=f_all.n_anda_approved.clip(upper=8)).groupby("q").n_comp_12m.agg(["median", "size"])
ax.bar(g.index, g["median"], color=BLUE, width=0.7)
for x, (m, n) in g.iterrows():
    ax.text(x, m + 0.2, f"n={n}", ha="center", color=INK2, fontsize=8)
ax.set_xlabel("generics already approved & waiting at decision date (8 = 8+)")
ax.set_ylabel("median competitors at 12 months")
ax.set_title("Queued approvals predict the crowd")
fig.tight_layout(); fig.savefig(FIG / "04_competition_drivers.png"); plt.show()
""")

code(r"""
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.hist(np.log10(f_all.spend), bins=30, color=BLUE, edgecolor="white", linewidth=1)
ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"${10**v/1e3:,.0f}K" if v < 6 else (f"${10**v/1e6:,.0f}M" if v < 9 else f"${10**v/1e9:,.0f}B")))
ax.set_xlabel("brand Medicare Part D spend (log scale)"); ax.set_ylabel("launches")
spread = f_all.spend.quantile(0.9) / f_all.spend.quantile(0.1)
ax.set_title(f"Market size varies ~{spread:,.0f}x between the 10th and 90th percentile")
fig.savefig(FIG / "05_market_size.png"); plt.show()
""")

md(r"""
**Takeaways from the exploration**

* Competition is the main driver of price. With 1-2 generics the generic price stays at ~75-80% of brand
  through year 1. With 6+ generics it starts below half the brand price and is under 10% by month 12.
* The number of generics already approved and waiting is a strong, public, early signal of how crowded a
  launch will be.
* Market size spans several orders of magnitude. That will matter a lot later.

## 4. Features (no peeking)

Every launch gets a **decision date** = 12 months before launch (and never later than the backtest's
January cut-off). Features only use what was public then:

| Feature group | Examples |
|---|---|
| Market size | brand Medicare spend, claims, patients, growth, cost per claim (Part D year published by the decision date - CMS publishes ~17 months after year end) |
| Brand | NADAC unit price, number of NDCs/strengths, years on market, 505(b)(2) NDA holders |
| Competition signals | ANDAs already approved, tentative approvals, years since first ANDA approval, authorized generic already priced |
| Product | dosage form group, combination product, opioid / antipsychotic / antibiotic flags |

Targets: `n_comp_12m` and `r_avg12`. Revenue for a new entrant in year 1:

$$\text{revenue} = \text{brand spend} \times 3.0 \times 0.85 \times \frac{\text{price ratio}}{\text{competitors} + 1}$$

(3.0 scales Medicare to the whole US retail market; 0.85 = share of volume that moves to generics in year 1.)
""")

code(r"""
f_all[["market", "launch", "feat_year", "spend", "n_anda_approved", "n_anda_tentative", "brand_age_yrs",
       "form_cat", "n_comp_12m", "r_avg12"]].sort_values("launch").tail(8)
""")

md(r"""
## 5. Rolling backtest set-up

Every 1 January from 2018 to 2025 we pretend to be the company:

* **train** on launches whose 12-month outcome was already known (launch + 12 months ≤ decision date)
* **score** the launches that happen in the following 12 months, using features as of the decision date
* compare against what actually happened

Two model families, fixed up front:

* **GLM** - Poisson regression (competitors) and ridge regression on log price ratio (erosion). With ~60-155
  training launches this is the main model.
* **LightGBM** - small, heavily regularised trees, as the challenger.

Plus two simple rules a planning team might use instead of a model:

* **Biggest market** - rank by brand spend
* **Spend ÷ queue** - brand spend ÷ (ANDAs already approved + 2)
""")

code(r"""
rounds = []
for yr in range(2018, 2026):
    D = pd.Timestamp(f"{yr}-01-01")
    df = build(L, D)
    df = df[df.spend.notna() & df.spend_launch_m1.notna()]
    tr = df[df.launch + pd.DateOffset(months=12) <= D]
    te = df[(df.launch >= D) & (df.launch < D + pd.DateOffset(months=12))].copy()
    te["round"], te["n_train"] = yr, len(tr)
    te["real"] = realised_revenue(te) / 1e6
    te["naive_n"] = tr.n_comp_12m.median()
    te["naive_r"] = tr.r_avg12.median()
    te["ev_naive"] = revenue(te.spend, 1, (tr.r_avg12 / (tr.n_comp_12m + 1)).mean()) / 1e6
    for kind in ("glm", "lgb"):
        cm, em = CompetitorModel(kind).fit(tr), ErosionModel(kind).fit(tr)
        te[f"n_{kind}"], te[f"r_{kind}"] = cm.predict(te), em.predict_median(te)
        te[f"ev_{kind}"] = revenue(te.spend, em.predict(te), cm.expected_share(te)) / 1e6
    te["ev_biggest"] = te.spend / 1e6
    te["ev_queue"] = te.spend / (te.n_anda_approved + 2) / 1e6
    rounds.append(te)

P = pd.concat(rounds, ignore_index=True)
P.to_parquet(ROOT / "data/processed/backtest_predictions.parquet", index=False)
P.groupby("round").agg(training_launches=("n_train", "first"), candidates=("market", "size")).T
""")

md("## 6. Model accuracy")

code(r"""
def mae(a, b): return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))
def within_round_rho(col):
    return P.groupby("round").apply(lambda g: spearmanr(g[col], g.real).correlation).mean()

acc = pd.DataFrame({
    "competitors MAE": [mae(P.n_comp_12m, P.naive_n), mae(P.n_comp_12m, P.n_glm), mae(P.n_comp_12m, P.n_lgb)],
    "competitors Spearman": [np.nan, spearmanr(P.n_comp_12m, P.n_glm).correlation, spearmanr(P.n_comp_12m, P.n_lgb).correlation],
    "price ratio MAE": [mae(P.r_avg12, P.naive_r), mae(P.r_avg12, P.r_glm), mae(P.r_avg12, P.r_lgb)],
    "price ratio Spearman": [np.nan, spearmanr(P.r_avg12, P.r_glm).correlation, spearmanr(P.r_avg12, P.r_lgb).correlation],
    "revenue: median abs log error": [np.median(np.abs(np.log(P[c] / P.real))) for c in ("ev_naive", "ev_glm", "ev_lgb")],
    "revenue: within 2x of actual": [np.mean(np.abs(np.log(P[c] / P.real)) < np.log(2)) for c in ("ev_naive", "ev_glm", "ev_lgb")],
}, index=["naive (training median)", "GLM", "LightGBM"])
acc.to_csv(TAB / "accuracy.csv")
acc
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
ax.scatter(P.n_glm, P.n_comp_12m, s=36, color=BLUE, alpha=0.65, edgecolor="white", linewidth=1)
lim = [0.8, max(P.n_comp_12m.max(), P.n_glm.max()) * 1.1]
ax.plot(lim, lim, color=GRAY, lw=1, ls="--"); ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("predicted competitors (GLM)"); ax.set_ylabel("actual competitors at 12 months")
ax.set_title("Model A: competitors (out-of-sample)")

ax = axes[1]
ax.scatter(P.ev_glm, P.real, s=36, color=BLUE, alpha=0.65, edgecolor="white", linewidth=1)
lim = [min(P.ev_glm.min(), P.real.min()) * 0.8, max(P.ev_glm.max(), P.real.max()) * 1.2]
ax.plot(lim, lim, color=GRAY, lw=1, ls="--"); ax.set_xscale("log"); ax.set_yscale("log")
money = mtick.FuncFormatter(lambda v, _: f"${v:,.0f}M" if v >= 1 else f"${v*1000:,.0f}K")
ax.xaxis.set_major_formatter(money); ax.yaxis.set_major_formatter(money)
ax.set_xlabel("predicted year-1 revenue for a new entrant"); ax.set_ylabel("actual (realised) revenue")
ax.set_title("Revenue forecast (out-of-sample)")
fig.tight_layout(); fig.savefig(FIG / "06_model_accuracy.png"); plt.show()
""")

md(r"""
### What drives the predictions

GLM coefficients from the final (January 2024) training set. Features are standardised, so bars are
comparable: the effect of a one-standard-deviation change.
""")

code(r"""
D = pd.Timestamp("2024-01-01")
df24 = build(L, D); df24 = df24[df24.spend.notna() & df24.spend_launch_m1.notna()]
tr24 = df24[df24.launch + pd.DateOffset(months=12) <= D]
cm24, em24 = CompetitorModel("glm").fit(tr24), ErosionModel("glm").fit(tr24)
cols = design(tr24).columns
coef = pd.DataFrame({"competitors (log-rate)": cm24.m[-1].coef_, "price ratio (log)": em24.m[-1].coef_}, index=cols)
top = coef.reindex(coef["competitors (log-rate)"].abs().sort_values(ascending=False).index).head(10)

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, c, col in zip(axes, top.columns, [BLUE, ORANGE]):
    ax.barh(top.index[::-1], top[c][::-1], color=col, height=0.6)
    ax.axvline(0, color=GRAY, lw=1); ax.set_title(c); ax.grid(axis="y", visible=False)
fig.suptitle("Top drivers (standardised GLM coefficients)", x=0.01, ha="left", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG / "07_drivers.png"); plt.show()
coef.round(3).to_csv(TAB / "glm_coefficients.csv")
top.round(3)
""")

md(r"""
Reading the drivers: bigger markets (spend, patients) and more generics already approved mean more
competitors. More competitors in turn mean a lower price ratio. Hard-to-make forms (injectables,
inhalers) and combination products see fewer entrants and keep more of the price.

## 7. Portfolio backtest: does the model pick better products?

Each January the company picks its top-K candidates (K = a quarter, a third or half of that year's
candidates). We add up the revenue a new entrant would **actually** have earned in year 1 on those picks.
"Perfect foresight" ranks by realised revenue: the ceiling no method can beat.
""")

code(r"""
methods = {"GLM model": "ev_glm", "LightGBM model": "ev_lgb", "Biggest market": "ev_biggest",
           "Spend ÷ queue rule": "ev_queue", "Perfect foresight": "real"}

def captured(frame, col, frac):
    tot = 0.0
    for _, g in frame.groupby("round"):
        k = max(1, int(round(frac * len(g))))
        tot += g.real.values[np.argsort(-g[col].values)[:k]].sum()
    return tot

port = pd.DataFrame({f"top {int(f*100)}%": {m: captured(P, c, f) for m, c in methods.items()} for f in (0.25, 0.33, 0.5)})
vs_big = port / port.loc["Biggest market"] - 1
vs_rand = {}
rng = np.random.default_rng(0)
for f in (0.25, 0.33, 0.5):
    sims = [captured(P.assign(rnd=rng.random(len(P))), "rnd", f) for _ in range(500)]
    vs_rand[f"top {int(f*100)}%"] = np.mean(sims)
port.loc["Random picks (avg)"] = pd.Series(vs_rand)

print("Year-1 revenue captured, $M, summed over 8 decision rounds")
display(port.round(0))
print("Change vs 'Biggest market' rule")
display((port / port.loc["Biggest market"] - 1).style.format("{:+.1%}"))
port.round(1).to_csv(TAB / "portfolio_revenue.csv")
""")

code(r"""
# bootstrap: resample candidates within each round, re-pick, compare GLM vs Biggest market (top third)
rng = np.random.default_rng(42)
boot = {"GLM model": [], "Spend ÷ queue rule": [], "Perfect foresight": []}
for _ in range(1000):
    S = pd.concat([g.sample(len(g), replace=True, random_state=int(rng.integers(1e9))) for _, g in P.groupby("round")])
    base = captured(S, "ev_biggest", 0.33)
    for m in boot:
        boot[m].append(captured(S, methods[m], 0.33) / base - 1)
ci = pd.DataFrame({m: {"median": np.median(v), "2.5%": np.percentile(v, 2.5), "97.5%": np.percentile(v, 97.5),
                       "P(beats biggest)": np.mean(np.array(v) > 0)} for m, v in boot.items()}).T
ci.to_csv(TAB / "bootstrap_uplift.csv")
ci.style.format({"median": "{:+.1%}", "2.5%": "{:+.1%}", "97.5%": "{:+.1%}", "P(beats biggest)": "{:.0%}"})
""")

code(r"""
order = ["Perfect foresight", "Spend ÷ queue rule", "LightGBM model", "GLM model", "Biggest market", "Random picks (avg)"]
share = (port["top 33%"] / port.loc["Perfect foresight", "top 33%"]).reindex(order)
colors = [AQUA, ORANGE, BLUE, BLUE, GRAY, GRAY]

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.barh(share.index[::-1], share.values[::-1], color=colors[::-1], height=0.6)
for y, v in enumerate(share.values[::-1]):
    ax.text(v + 0.01, y, f"{v:.0%}", va="center", color=INK)
ax.xaxis.set_major_formatter(mtick.PercentFormatter(1)); ax.set_xlim(0, 1.12); ax.grid(axis="y", visible=False)
ax.set_xlabel("share of the best possible year-1 revenue (top third of candidates, 2018-2025)")
ax.set_title("Every sensible method gets close to the ceiling; random picks do not")
fig.savefig(FIG / "08_portfolio.png"); plt.show()
""")

md(r"""
**Why the models don't beat the simple rule by much.** Year-1 revenue = size × price ratio ÷ (competitors + 1).
Brand spend varies by a factor of a thousand or more across candidates, while price ratio ÷ (competitors + 1)
varies by maybe ten. So the ranking is mostly decided by size, which everyone can see. Even perfect
foresight only beats "biggest market first" by a modest margin. The models' gains are in the middle of the
list - telling apart two similar-sized markets - and in forecasting how much each launch will earn.

## 8. Case study: the January 2024 decision
""")

code(r"""
c24 = P[P["round"] == 2024].copy()
k = int(round(len(c24) / 3))
c24["GLM pick"] = c24.ev_glm.rank(ascending=False) <= k
c24["Biggest pick"] = c24.ev_biggest.rank(ascending=False) <= k
c24["brand"] = c24.main_brand
view = c24.sort_values("ev_glm", ascending=False)[
    ["brand", "launch", "spend", "n_anda_approved", "n_glm", "n_comp_12m", "r_glm", "r_avg12", "ev_glm", "real", "GLM pick", "Biggest pick"]]
view = view.rename(columns={"spend": "brand spend ($)", "n_anda_approved": "queued ANDAs", "n_glm": "pred. comp.",
                            "n_comp_12m": "actual comp.", "r_glm": "pred. price ratio", "r_avg12": "actual price ratio",
                            "ev_glm": "pred. rev $M", "real": "actual rev $M"})
view["launch"] = view.launch.dt.strftime("%Y-%m")
view.to_csv(TAB / "case_2024.csv", index=False)
print(f"{len(c24)} candidates launching in 2024; company picks top {k}")
print(f"GLM picks earned ${c24.loc[c24['GLM pick'], 'real'].sum():,.0f}M vs Biggest-market picks ${c24.loc[c24['Biggest pick'], 'real'].sum():,.0f}M")
view.style.format({"brand spend ($)": "${:,.0f}", "pred. comp.": "{:.1f}", "pred. price ratio": "{:.0%}",
                   "actual price ratio": "{:.0%}", "pred. rev $M": "{:,.1f}", "actual rev $M": "{:,.1f}"})
""")

md(r"""
## 9. Today's pipeline: brands that have not gone generic yet

The same models, trained on every launch with a known outcome, scoring brand markets that are still
generic-free in NADAC today (December 2026) but have at least one ANDA approved or tentatively approved,
i.e. a generic is coming. This is the list a planning team would actually use.
""")

code(r"""
TODAY = pd.Timestamp("2026-12-01")
launched = set(mp[mp.cls == "G"].market)
brand_now = set(mp[(mp.cls == "B") & (mp.month >= "2026-06-01")].market)
cand = mk[mk.market.isin(brand_now) & ~mk.market.isin(launched) & (mk.n_generic_sponsors_total > 0)][["market"]].copy()
cand["launch"] = TODAY + pd.DateOffset(months=12)   # placeholder so the feature cut-off = today
for col in ["n_comp_12m", "r_avg12", "months_observed"]:
    cand[col] = np.nan

dfa = build(L, TODAY); dfa = dfa[dfa.spend.notna() & dfa.spend_launch_m1.notna()]
train_all = dfa[dfa.launch + pd.DateOffset(months=12) <= TODAY]
cmA, emA = CompetitorModel("glm").fit(train_all), ErosionModel("glm").fit(train_all)

pipe = build(cand, TODAY)
pipe = pipe[pipe.spend.notna()].copy()
pipe["pred_competitors"] = cmA.predict(pipe)
pipe["pred_price_ratio"] = emA.predict(pipe)
pipe["pred_rev_m"] = revenue(pipe.spend, pipe.pred_price_ratio, cmA.expected_share(pipe)) / 1e6
pipe["brand"] = pipe.main_brand
watch = pipe.sort_values("pred_rev_m", ascending=False)[
    ["brand", "market", "form_cat", "spend", "n_anda_approved", "n_anda_tentative", "pred_competitors", "pred_price_ratio", "pred_rev_m", "dev_cost_m"]].head(15)
print(f"trained on {len(train_all)} launches; {len(pipe)} brand markets with a generic on the way")
watch.to_csv(TAB / "pipeline_2027.csv", index=False)
watch.style.format({"spend": "${:,.0f}", "pred_competitors": "{:.1f}", "pred_price_ratio": "{:.0%}", "pred_rev_m": "${:,.1f}M", "dev_cost_m": "${:.1f}M"})
""")

md(r"""
## 10. Conclusions

1. **Approval ≠ launch.** Launch dates have to come from prices; a meaningful share of generics wait 2+
   years after approval because of patent settlements.
2. **Competition drives price.** 1-2 generics keep most of the brand price in year 1; 6+ generics take
   it below 10% within a year.
3. **The models forecast better than a naive baseline** (out-of-sample, 104 launches, 2018-2025):
   competitor-count error drops by ~18% and the typical revenue forecast error falls from ~2.3x to ~1.8x.
4. **But they do not pick a better portfolio than "biggest market first".** Market size dominates the
   ranking, and even perfect foresight only beats that rule by single digits. The GLM's portfolio was a
   few % *worse*, LightGBM's ~1% better - both well inside the bootstrap noise.
5. **Practical recommendation:** shortlist by market size (or spend ÷ queued filers), then use the
   models for what they are good at - forecasting each launch's revenue, price path and crowd for
   budgeting, launch-quantity and pricing decisions.

Numbers below are computed from the outputs above; the PDF in `reports/` summarises them.

**Limitations worth knowing**

* Medicare Part D is only part of the US market; the 3.0 scale-up and 0.85 generic share are assumptions.
  They scale every candidate equally, so rankings don't change, but absolute $ do.
* "Competitors" = labelers priced in NADAC. Authorized generics count as competitors; 180-day first-filer
  exclusivity is not modelled separately.
* Candidates in the backtest are launches that *did* happen. A real team also has to guess *when* a launch
  will happen (patent litigation); the same simplification applies to every method compared.
* About 150-180 usable launches since 2014 - enough for simple models, not for deep ones.
* For launches in 2014-2015, no Part D year was public yet at the decision date; 2013 data is used.
""")

code(r"""
best = port.loc["Perfect foresight", "top 33%"]
summary = {
    "launches_detected": int(len(L_all)),
    "launches_modelled": int(len(f_all)),
    "backtest_candidates": int(len(P)),
    "competitor_mae_naive": acc.loc["naive (training median)", "competitors MAE"],
    "competitor_mae_glm": acc.loc["GLM", "competitors MAE"],
    "competitor_rho_glm": acc.loc["GLM", "competitors Spearman"],
    "price_mae_naive": acc.loc["naive (training median)", "price ratio MAE"],
    "price_mae_glm": acc.loc["GLM", "price ratio MAE"],
    "price_rho_glm": acc.loc["GLM", "price ratio Spearman"],
    "rev_err_naive": acc.loc["naive (training median)", "revenue: median abs log error"],
    "rev_err_glm": acc.loc["GLM", "revenue: median abs log error"],
    "share_of_ceiling": (port["top 33%"] / best).round(3).to_dict(),
    "uplift_vs_biggest_top33": (port["top 33%"] / port.loc["Biggest market", "top 33%"] - 1).round(3).to_dict(),
    "bootstrap": ci.round(3).to_dict(orient="index"),
}
json.dump(summary, open(TAB / "summary.json", "w"), indent=2, default=float)

print(f"Competitors: MAE {summary['competitor_mae_naive']:.2f} (naive) -> {summary['competitor_mae_glm']:.2f} (GLM), "
      f"rank correlation {summary['competitor_rho_glm']:.2f}")
print(f"Price ratio: MAE {summary['price_mae_naive']:.3f} -> {summary['price_mae_glm']:.3f}, rank corr {summary['price_rho_glm']:.2f}")
print(f"Revenue forecast typical error: {np.exp(summary['rev_err_naive']):.2f}x -> {np.exp(summary['rev_err_glm']):.2f}x")
print("Portfolio (top third), change vs biggest-market rule:")
for k_, v in summary["uplift_vs_biggest_top33"].items():
    print(f"   {k_:22s} {v:+.1%}")
""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "generic_launch_opportunity.ipynb")
print("written")
