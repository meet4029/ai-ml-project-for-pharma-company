"""Builds reports/conclusions.pdf from the notebook's saved tables and figures.
Run after the notebook:  .venv/bin/python reports/build_report.py
"""
import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent
T, F = R / "tables", R / "figures"
s = json.load(open(T / "summary.json"))
acc = pd.read_csv(T / "accuracy.csv", index_col=0)
port = pd.read_csv(T / "portfolio_revenue.csv", index_col=0)
boot = pd.read_csv(T / "bootstrap_uplift.csv", index_col=0)
case = pd.read_csv(T / "case_2024.csv")
pipe = pd.read_csv(T / "pipeline_2027.csv")


def img(name, width="100%"):
    b = base64.b64encode((F / name).read_bytes()).decode()
    return f'<img src="data:image/png;base64,{b}" style="width:{width}">'


def pct(x, sign=True):
    return f"{x:+.0%}" if sign else f"{x:.0%}"


up = s["uplift_vs_biggest_top33"]
rev_naive, rev_glm = np.exp(s["rev_err_naive"]), np.exp(s["rev_err_glm"])
comp_gain = 1 - s["competitor_mae_glm"] / s["competitor_mae_naive"]

port_rows = "".join(
    f"<tr><td>{m}</td>" + "".join(f"<td class=n>${port.loc[m, c]:,.0f}M</td>" for c in port.columns)
    + f"<td class=n>{port.loc[m, 'top 33%'] / port.loc['Biggest market', 'top 33%'] - 1:+.1%}</td></tr>"
    for m in ["Perfect foresight", "LightGBM model", "Biggest market", "Spend ÷ queue rule", "GLM model", "Random picks (avg)"])

boot_rows = "".join(
    f"<tr><td>{m}</td><td class=n>{r['median']:+.1%}</td><td class=n>{r['2.5%']:+.1%} to {r['97.5%']:+.1%}</td>"
    f"<td class=n>{r['P(beats biggest)']:.0%}</td></tr>" for m, r in boot.iterrows())

acc_rows = "".join(
    f"<tr><td>{m}</td><td class=n>{r['competitors MAE']:.2f}</td><td class=n>{r['price ratio MAE']:.3f}</td>"
    f"<td class=n>{np.exp(r['revenue: median abs log error']):.2f}x</td><td class=n>{r['revenue: within 2x of actual']:.0%}</td></tr>"
    for m, r in acc.iterrows())

case_rows = "".join(
    f"<tr><td>{r['brand']}</td><td>{r['launch']}</td><td class=n>${r['brand spend ($)']/1e6:,.0f}M</td>"
    f"<td class=n>{r['pred. comp.']:.1f}</td><td class=n>{r['actual comp.']:.0f}</td>"
    f"<td class=n>{r['pred. price ratio']:.0%}</td><td class=n>{r['actual price ratio']:.0%}</td>"
    f"<td class=n>${r['pred. rev $M']:,.1f}M</td><td class=n>${r['actual rev $M']:,.1f}M</td>"
    f"<td>{'●' if r['GLM pick'] else ''}</td><td>{'●' if r['Biggest pick'] else ''}</td></tr>"
    for _, r in case.iterrows())

pipe_rows = "".join(
    f"<tr><td>{r['brand']}</td><td>{r['market'].split(' | ')[0].title()[:34]}</td><td>{r['form_cat'].replace('_', ' ')}</td>"
    f"<td class=n>${r['spend']/1e6:,.0f}M</td><td class=n>{r['n_anda_approved']:.0f} / {r['n_anda_tentative']:.0f}</td>"
    f"<td class=n>{r['pred_competitors']:.1f}</td><td class=n>{r['pred_price_ratio']:.0%}</td><td class=n>${r['pred_rev_m']:,.0f}M</td></tr>"
    for _, r in pipe.head(10).iterrows())

HEAD = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
@page {{ size: A4; margin: 16mm 15mm 16mm 15mm; }}
body {{ font-family: "Inter", "Helvetica Neue", Arial, sans-serif; color:#191919; font-size:10pt; line-height:1.45; }}
h1 {{ font-size:20pt; margin:0 0 4pt; }} h2 {{ font-size:13pt; margin:16pt 0 6pt; border-bottom:1px solid #ddd; padding-bottom:3pt; }}
h3 {{ font-size:10.5pt; margin:10pt 0 4pt; }}
.sub {{ color:#666; margin-bottom:12pt; }}
.kpis {{ display:flex; gap:8pt; margin:10pt 0 4pt; }}
.kpi {{ flex:1; border:1px solid #e3e3e3; border-radius:6px; padding:7pt 9pt; }}
.kpi .v {{ font-size:16pt; font-weight:700; }} .kpi .l {{ color:#666; font-size:8.5pt; }}
table {{ border-collapse:collapse; width:100%; font-size:8.6pt; margin:4pt 0 6pt; }}
th {{ text-align:left; color:#666; font-weight:600; border-bottom:1px solid #bbb; padding:3pt 4pt; }}
td {{ border-bottom:1px solid #eee; padding:3pt 4pt; }} td.n, th.n {{ text-align:right; font-variant-numeric: tabular-nums; }}
.box {{ background:#f5f8fd; border-left:3px solid #257de0; padding:7pt 10pt; margin:8pt 0; }}
.warn {{ background:#fdf6f1; border-left:3px solid #f47230; padding:7pt 10pt; margin:8pt 0; }}
.pb {{ page-break-before: always; }} .small {{ font-size:8.5pt; color:#666; }}
ul {{ margin:4pt 0 4pt 16pt; padding:0; }} li {{ margin-bottom:3pt; }}
.two {{ display:flex; gap:10pt; }} .two > div {{ flex:1; }}
img {{ display:block; margin:4pt auto; }}
.keep, .two, table, .box, .warn, .kpis, img {{ break-inside: avoid; }}
h2, h3 {{ break-after: avoid; }}
td {{ white-space: nowrap; }} td.wrap {{ white-space: normal; }}
</style></head><body>"""

TITLE = f"""<h1>Generic Launch Opportunity Scoring &amp; Price Erosion Forecasting</h1>
<div class="sub">Conclusions report · public FDA, CMS Medicare Part D and Medicaid NADAC data (2013–2026) ·
backtested on {s['backtest_candidates']} generic launches, 2018–2025</div>"""

BODY = f"""

<h2>Executive summary</h2>
<p>A mid-size generic manufacturer can only launch a handful of products a year. This project asks whether a
model that predicts <b>how many competitors</b> will enter and <b>how far prices will fall</b> helps choose
better launches than the rules planning teams already use.</p>

<div class="kpis">
  <div class="kpi"><div class="v">{s['launches_detected']}</div><div class="l">generic launches detected from weekly prices, 2014–2026</div></div>
  <div class="kpi"><div class="v">−{comp_gain:.0%}</div><div class="l">error in predicting # competitors vs naive baseline</div></div>
  <div class="kpi"><div class="v">{rev_naive:.1f}x → {rev_glm:.1f}x</div><div class="l">typical error of year-1 revenue forecast</div></div>
  <div class="kpi"><div class="v">{pct(up['GLM model'])} / {pct(up['LightGBM model'])}</div><div class="l">portfolio revenue vs “biggest market first” (GLM / LightGBM)</div></div>
</div>

<div class="box"><b>Bottom line.</b> The models forecast each launch's revenue clearly better than a naive
estimate, but they <b>do not</b> pick a meaningfully better portfolio than simply going after the biggest
brands. Market size dominates the ranking: even perfect foresight beats “biggest market first” by only
{up['Perfect foresight']:+.0%} on the top third of candidates. The value of the model is in forecasting
(budgets, launch quantities, pricing), not in choosing which products to file.</div>

<h2>1. The question and the approach</h2>
<p>First-year revenue for a new generic entrant is roughly</p>
<p style="text-align:center"><b>brand spend × 3.0 × 0.85 × price ratio ÷ (competitors + 1)</b></p>
<p class="small">3.0 scales Medicare Part D to the US retail market; 0.85 is the share of volume that moves to
generics in year 1. Both are assumptions that scale all candidates equally.</p>
<ul>
<li><b>Market</b> = active ingredient + dosage form/route (e.g. lurasidone tablets).</li>
<li><b>Launch date</b> = first month a generic is priced in NADAC (not the FDA approval date).</li>
<li><b>Outcomes</b> = distinct generic labelers in 12 months; average generic price ÷ pre-launch brand price.</li>
<li><b>Features</b> use only information public at the decision date: Medicare spend (with CMS's ~17-month
publication lag), brand price and age, ANDAs already approved or tentatively approved, dosage form.</li>
<li><b>Models</b>: Poisson GLM + ridge regression (main), LightGBM (challenger), fixed before testing.</li>
<li><b>Backtest</b>: every 1 January 2018–2025, train on launches with known outcomes, score the next 12
months of launches, compare picks against what really happened.</li>
</ul>

<div class="keep"><h2>2. Findings from the data</h2>
<div class="two"><div>{img('01_approval_to_launch.png')}</div><div>{img('02_lurasidone.png')}</div></div>
<p><b>FDA approval is not launch.</b> The median gap between first generic approval and launch is about 7
months, but 28% of launches came more than two years after approval, typically because of patent
settlements (e.g. ticagrelor: approved 2018, launched 2025). <b>Crowded launches collapse prices:</b>
generic lurasidone launched with 15 labelers and sold at ~1% of the brand price within weeks.</p></div>

<div class="keep">{img('03_erosion_curves.png', '72%')}{img('04_competition_drivers.png', '92%')}</div>
<p><b>Competition sets the price.</b> With 1–2 generics, the generic price holds at ~75–80% of brand through
year 1. With 6+, it starts below half and is under 10% by month 12. <b>The number of generics already
approved and waiting</b> is a public early signal of how crowded a launch will be.</p>
{img('05_market_size.png', '62%')}
<p><b>Market size spans orders of magnitude</b>, far more than the spread in price ratio ÷ competitors. This
explains the portfolio result below.</p>

<h2>3. Model accuracy (out-of-sample, {s['backtest_candidates']} launches)</h2>
<table><tr><th>Method</th><th class=n>Competitors MAE</th><th class=n>Price ratio MAE</th>
<th class=n>Revenue: typical error</th><th class=n>Revenue: within 2x</th></tr>{acc_rows}</table>
{img('06_model_accuracy.png', '92%')}
<p>The GLM is the best forecaster overall: competitor error down {comp_gain:.0%}, typical revenue error from
{rev_naive:.1f}x to {rev_glm:.1f}x, and more launches forecast within a factor of two. LightGBM overfits with
only 60–155 training launches per round. Price erosion remains hard to predict before launch
(rank correlation {s['price_rho_glm']:.2f}).</p>

<div class="keep"><h3>What drives the predictions</h3>
{img('07_drivers.png', '85%')}</div>
<p>Bigger markets and more queued ANDA approvals bring more competitors and lower prices; injectables,
transdermals and other hard-to-make forms attract fewer entrants.</p>

<h2>4. Portfolio backtest</h2>
<p>Each January the company picks the top quarter, third or half of that year's candidates. Revenue below
is what a new entrant would actually have earned in year 1, summed over eight decision rounds.</p>
<table><tr><th>Method</th>{''.join(f'<th class=n>{c}</th>' for c in port.columns)}<th class=n>vs biggest (top 33%)</th></tr>{port_rows}</table>
{img('08_portfolio.png', '85%')}
<div class="keep"><h3>Is any difference real? (bootstrap, 1,000 resamples, top third)</h3>
<table><tr><th>Method vs “biggest market first”</th><th class=n>median</th><th class=n>95% interval</th><th class=n>P(beats rule)</th></tr>{boot_rows}</table>
<div class="warn">No method is reliably better than ranking by market size. The intervals for the GLM and the
spend ÷ queue rule both straddle zero. The ceiling itself is small: perfect knowledge of the future adds
only single-digit to low-double-digit percent. <b>A revenue gain of 20%+ from product selection alone is not
supported by this data.</b></div></div>

<div class="keep"><h2>5. Case study: the January 2024 decision</h2>
<p>13 candidates launched in 2024; the company picks 4. Both the GLM and the biggest-market rule chose the
same four products. The miss that matters is Myrbetriq: the model expected ~10 competitors and a collapsed
price, but only 2 generics launched and prices held, making it by far the most valuable launch of the year.
Both approaches still picked it, because of its size.</p>
<table><tr><th>Brand</th><th>Launch</th><th class=n>Brand spend</th><th class=n>Pred. comp.</th><th class=n>Actual</th>
<th class=n>Pred. price</th><th class=n>Actual</th><th class=n>Pred. rev</th><th class=n>Actual rev</th><th>GLM</th><th>Big</th></tr>{case_rows}</table></div>

<h2>6. Today's pipeline (scored December 2026)</h2>
<p>Brands still without a generic in NADAC but with at least one ANDA approved or tentatively approved,
ranked by forecast year-1 revenue for a new entrant (GLM trained on all {s['launches_modelled']} modelled launches).
Launch timing is not predicted: several of these are blocked by patents for years.</p>
<table><tr><th>Brand</th><th>Molecule</th><th>Form</th><th class=n>Medicare spend</th><th class=n>ANDAs appr. / tent.</th>
<th class=n>Pred. comp.</th><th class=n>Pred. price</th><th class=n>Pred. year-1 rev</th></tr>{pipe_rows}</table>

<div class="keep"><h2>7. Recommendations</h2>
<ul>
<li><b>Shortlist by market size</b> (or spend ÷ queued filers). It is simple, transparent and as good as
any model tested here for choosing products.</li>
<li><b>Use the models for forecasting</b>: expected competitors, price path and revenue for each launch, to
set budgets, launch quantities and contract pricing, where a 2.3x → 1.8x error reduction is worth money.</li>
<li><b>Next steps that could change the selection result</b>: model 180-day first-filer exclusivity and
patent litigation timing, add commercial (IQVIA) data beyond Medicare, and extend the revenue window to 3
years so price-erosion differences count for more.</li>
</ul>

</div><div class="keep"><h2>8. Limitations</h2>
<ul class="small">
<li>Medicare Part D is one payer; the 3.0 scale-up and 0.85 generic share are assumptions.</li>
<li>Competitors = labelers priced in NADAC; authorized generics count; first-filer exclusivity not modelled.</li>
<li>Backtest candidates are launches that did happen; real teams also face timing uncertainty.</li>
<li>~180 usable launches since 2014 limits model complexity; 2014–15 launches use 2013 Part D data.</li>
<li>About 3% of NADAC price records could not be linked to an FDA market.</li>
</ul></div>"""

html = HEAD + TITLE + BODY + "</body></html>"
(R / "conclusions.html").write_text(html)

# the longer project report (cover, overview, results, appendix) is built by build_project_report.py,
# which imports HEAD and BODY from here
import os
import subprocess


def render(html_path, pdf_path):
    """render with Chromium via Playwright (Node) - html_to_pdf.js sits next to this file"""
    env = dict(os.environ, NODE_PATH=subprocess.run(["npm", "root", "-g"], capture_output=True, text=True).stdout.strip())
    subprocess.run(["node", str(R / "html_to_pdf.js"), str(html_path), str(pdf_path)], check=True, env=env)
    print("wrote", pdf_path)


if __name__ == "__main__":
    render(R / "conclusions.html", R / "conclusions.pdf")
