"""Builds reports/project_report.pdf: cover + project overview + results (the
conclusions report) + appendix on code and deployment.
Run after the notebook:  .venv/bin/python reports/build_project_report.py
"""
from pathlib import Path

from build_report import BODY, HEAD, R, render, s

ROOT = R.parent
REPO = "github.com/meet4029/ai-ml-project-for-pharma-company"

MODULES = [
    ("src/gom/ingest.py", "Downloads FDA, CMS Part D and Medicaid NADAC data; optional upload to S3"),
    ("src/gom/markets.py", "Builds brand markets (ingredient + form) and FDA approval history from Drugs@FDA"),
    ("src/gom/launches.py", "Links NADAC prices to markets, detects real launches, measures competitors and price erosion"),
    ("src/gom/features.py", "Point-in-time feature table with CMS publication lag; development-cost assumptions"),
    ("src/gom/model.py", "Competitor model (Poisson), erosion model (log price ratio), revenue maths, knapsack"),
    ("notebooks/make_notebook.py", "Generates the analysis notebook (EDA, models, backtest, pipeline scoring)"),
    ("reports/build_report.py", "Builds the conclusions report from saved tables and figures"),
    ("tests/", "Unit tests: form groups, CMS publication lag, revenue formula, portfolio budget"),
]


def loc(path):
    p = ROOT / path
    files = [p] if p.is_file() else sorted(p.glob("*.py"))
    return sum(sum(1 for line in f.read_text().splitlines() if line.strip() and not line.strip().startswith("#"))
               for f in files)


module_rows = "".join(f"<tr><td><code>{m}</code></td><td class=n>{loc(m)}</td><td class=wrap>{d}</td></tr>"
                      for m, d in MODULES)

EXTRA_CSS = """<style>
.cover { height: 247mm; display:flex; flex-direction:column; justify-content:space-between; page-break-after: always; }
.cover h1 { font-size:28pt; line-height:1.15; margin-top:40mm; }
.cover .tag { color:#257de0; font-weight:700; letter-spacing:0.06em; font-size:9pt; text-transform:uppercase; }
.cover .meta td { border:none; padding:2pt 10pt 2pt 0; font-size:10pt; white-space:normal; }
.cover .meta td:first-child { color:#666; width:34mm; }
.part { color:#257de0; font-weight:700; letter-spacing:0.06em; font-size:9pt; text-transform:uppercase; margin-top:0; }
.flow { display:grid; grid-template-columns: 1fr 1fr 1fr; gap:5pt; margin:8pt 0; break-inside:avoid; }
.flow .st { flex:1; border:1px solid #cfdcf0; background:#f5f8fd; border-radius:6px; padding:6pt; font-size:8.3pt; }
.flow .st b { display:block; font-size:9pt; margin-bottom:2pt; }
.flow .ar { align-self:center; color:#9c9c9c; font-size:12pt; }
code { font-family: "SFMono-Regular", Menlo, Consolas, monospace; font-size:8.3pt; }
pre { background:#f6f6f6; border-radius:4px; padding:6pt 8pt; font-size:8pt; white-space:pre-wrap; break-inside:avoid; }
.newpage { page-break-before: always; }
</style>"""

COVER = f"""
<div class="cover">
  <div>
    <div class="tag">Project report · December 2026</div>
    <h1>Generic Launch Opportunity Scoring &amp; Price Erosion Forecasting</h1>
    <p style="font-size:12pt;color:#444;max-width:150mm">Predicting competition and price erosion for US
    generic drug launches from public FDA, Medicare and Medicaid data, and backtesting product-selection
    decisions from 2018 to 2025.</p>
    <table class="meta">
      <tr><td>Repository</td><td>{REPO}</td></tr>
      <tr><td>Repository owner</td><td>meet4029</td></tr>
      <tr><td>Data</td><td>Public US government data only (FDA, CMS, Medicaid), 2013–2026. Not affiliated
      with, commissioned by or based on data from any company.</td></tr>
      <tr><td>Scale</td><td>{s['launches_detected']} generic launches detected; {s['backtest_candidates']}
      scored out-of-sample in 8 yearly backtests</td></tr>
    </table>
  </div>
  <div class="box"><b>How this project was built.</b> The code, models, analysis notebook and this report
  were produced by Claude, Anthropic's AI assistant, in a guided session in December 2026. The repository
  owner set the brief (topic, scope, 12-week budget and AWS as the target platform) and reviewed the
  results. The commit history on GitHub records this. Changes the owner makes afterwards are listed in the
  repository README under “Changes made by hand”.</div>
</div>
"""

OVERVIEW = f"""
<div class="part">Part 1 · Project overview</div>
<h2 style="margin-top:4pt">The business problem</h2>
<p>When a brand drug loses patent protection, generic manufacturers race to launch copies. Most of the money
is made in the first year, and how much depends on three things: how big the brand market is, how many
other generics launch at the same time, and how far the price falls. A mid-size generic company can only
develop a handful of products a year, so choosing which launches to pursue is a high-stakes decision. This
project builds the data and models to support it, and tests honestly whether they improve on simple rules.</p>

<h2>Data sources</h2>
<table>
<tr><th>Source</th><th>Coverage</th><th class=wrap>Used for</th></tr>
<tr><td>FDA Drugs@FDA</td><td>every NDA and ANDA approval</td><td class=wrap>brand markets, approval dates, generics approved or tentatively approved and waiting</td></tr>
<tr><td>openFDA NDC directory</td><td>~139,000 product listings</td><td class=wrap>linking each NDC (package code) to its FDA application</td></tr>
<tr><td>CMS Medicare Part D, national</td><td>2013–2024, ~3,500 drugs/year</td><td class=wrap>market size: brand spend, claims, patients</td></tr>
<tr><td>Medicaid NADAC, weekly</td><td>Nov 2013 – Dec 2026, ~18 M price records</td><td class=wrap>real launch dates, brand and generic prices, competitor counts</td></tr>
</table>

<h2>Pipeline</h2>
<div class="flow">
  <div class="st"><b>1 · Ingest</b>Download FDA, CMS and NADAC files; convert to Parquet; optional S3 upload</div>
  <div class="st"><b>2 · Markets</b>4,386 brand markets (ingredient + form) with FDA approval history</div>
  <div class="st"><b>3 · Launches</b>Link 96.6% of NADAC records to markets; detect launches from first generic price</div>
  <div class="st"><b>4 · Features</b>Point-in-time features; nothing after the decision date</div>
  <div class="st"><b>5 · Models</b>Competitors (Poisson GLM / LightGBM); price erosion (ridge / LightGBM)</div>
  <div class="st"><b>6 · Backtest</b>8 yearly decision rounds; portfolio vs simple rules; bootstrap</div>
</div>

<h2>Key technical choices</h2>
<ul>
<li><b>Launch dates from prices, not approvals.</b> FDA approval often comes years before launch because of
patent settlements, so a launch is the first month a generic is priced in NADAC.</li>
<li><b>Linking 13 years of NDCs.</b> openFDA only lists current products (32% of 2014 NDCs). Propagating
matches through shared NADAC descriptions, plus a brand-name and dosage-form fallback, links 96.6% of
price records.</li>
<li><b>No look-ahead.</b> Each feature uses only data public at the decision date, including CMS's ~17-month
delay in publishing Medicare data.</li>
<li><b>Fair evaluation.</b> Model families were fixed before testing, then compared with simple rules and
with a perfect-foresight ceiling across eight rolling decision rounds, with bootstrap intervals.</li>
</ul>

<h2>Technology</h2>
<table>
<tr><th>Area</th><th class=wrap>Tools</th></tr>
<tr><td>Language and data</td><td class=wrap>Python 3.10, pandas 2.1, NumPy, PyArrow / Parquet</td></tr>
<tr><td>Modelling</td><td class=wrap>scikit-learn 1.3 (Poisson GLM, ridge), LightGBM 4.1 (incl. quantile models), SciPy</td></tr>
<tr><td>Optimisation</td><td class=wrap>PuLP (CBC) knapsack for budget-constrained portfolios</td></tr>
<tr><td>Analysis and reporting</td><td class=wrap>Jupyter, matplotlib, HTML-to-PDF via headless Chromium</td></tr>
<tr><td>Quality</td><td class=wrap>pytest unit tests, pinned requirements</td></tr>
<tr><td>Cloud (designed, not deployed)</td><td class=wrap>Docker, AWS S3, ECR, ECS Fargate, EventBridge Scheduler, Athena (see Appendix)</td></tr>
</table>
"""

RESULTS_INTRO = """
<div class="part" style="margin-top:18pt">Part 2 · Results and conclusions</div>
"""

APPENDIX = f"""
<div class="newpage"></div>
<div class="part">Appendix · Code and deployment</div>
<h2 style="margin-top:4pt">Repository structure</h2>
<table><tr><th>Path</th><th class=n>Lines</th><th class=wrap>Purpose</th></tr>{module_rows}</table>
<p class="small">Lines = non-blank, non-comment lines of Python.</p>

<h2>Reproducing the results</h2>
<pre>git clone https://{REPO}
cd ai-ml-project-for-pharma-company
uv venv -p 3.10 .venv &amp;&amp; uv pip install -p .venv -r requirements.txt ipykernel nbconvert
PYTHONPATH=src .venv/bin/python -m pytest tests
cd notebooks &amp;&amp; ../.venv/bin/jupyter lab generic_launch_opportunity.ipynb</pre>
<p>The repository includes the processed tables and the small part of the raw data that the notebook needs,
so it runs without any downloads. Rebuilding from scratch runs <code>gom.ingest</code>, <code>gom.markets</code>,
<code>gom.launches</code> and <code>gom.features</code> in order (about 5 minutes; the two FDA zip files must be
downloaded in a browser because fda.gov blocks scripted downloads).</p>

<h2>AWS deployment (designed, not yet deployed)</h2>
<ul>
<li><b>Storage:</b> S3 bucket with <code>raw/</code>, <code>interim/</code>, <code>processed/</code>,
<code>reports/</code> prefixes; public access blocked.</li>
<li><b>Compute:</b> Docker image in ECR, run monthly as an ECS Fargate task (2 vCPU / 8 GB, ~10 minutes,
≈ $0.05 per run) triggered by EventBridge Scheduler after the monthly NADAC update.</li>
<li><b>Access:</b> task role limited to get/put/list on the one bucket; budget alarm at $10/month.</li>
<li><b>Querying:</b> optional Glue crawler and Athena over the processed Parquet tables.</li>
</ul>
<p class="small">Step-by-step commands are in <code>infra/aws.md</code>; the container entry point is
<code>infra/run_pipeline.sh</code>.</p>
"""

html = (HEAD.replace("</style></head><body>", "</style>" + EXTRA_CSS + "</head><body>")
        + COVER + OVERVIEW + RESULTS_INTRO + BODY + APPENDIX + "</body></html>")
(R / "project_report.html").write_text(html)

if __name__ == "__main__":
    render(R / "project_report.html", R / "project_report.pdf")
