"""Link NADAC prices to markets, detect real generic launches and measure
what happened in the first 12 months.

Steps
1. openFDA NDC directory gives NDC -> application number (ANDA/NDA) for NDCs
   that are still listed. Application number -> market via Drugs@FDA.
2. NADAC descriptions ("LURASIDONE HCL 40 MG TABLET") are shared by every
   labeler's NDC, so a description inherits the market of its mapped NDCs.
   That takes coverage from ~30% (2014) to ~92% of all NDCs.
3. Launch = first month a generic-priced NDC appears for the market, provided
   the brand was already being priced in NADAC beforehand.
4. Outcomes per launch:
     n_comp_12m  distinct generic labelers priced within 12 months
     r_avg12     average generic price over months 1-12 as a share of the
                 pre-launch brand price (same strength)
     r_m3/m6/m12 the same ratio at single months, for erosion curves

Output: data/interim/nadac_monthly.parquet, data/interim/launches.parquet
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from gom.markets import load_products

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "interim"

FIRST_NADAC_MONTH = pd.Timestamp("2013-12-01")
LAST_NADAC_MONTH = pd.Timestamp("2026-11-01")   # last complete month


def _ndc11(pkg):
    p = pkg.split("-")
    if len(p) != 3:
        return None
    return p[0].zfill(5) + p[1].zfill(4) + p[2].zfill(2)


def ndc_to_application():
    recs = json.load(open(RAW / "openfda" / "drug-ndc-0001-of-0001.json"))["results"]
    rows = [(_ndc11(pk["package_ndc"]), r.get("application_number"))
            for r in recs for pk in r.get("packaging", [])]
    df = pd.DataFrame(rows, columns=["ndc", "appl"]).dropna()
    df = df[df.appl.str.match(r"^(ANDA|NDA)\d+$")]
    df["ApplNo"] = df.appl.str.extract(r"(\d+)")[0].str.zfill(6)
    return df.drop_duplicates("ndc")[["ndc", "ApplNo"]]


def application_to_market(products):
    # an application nearly always covers one market; when it covers more,
    # take the one with most product rows
    c = products.groupby(["ApplNo", "market"]).size().rename("n").reset_index()
    return c.sort_values("n", ascending=False).drop_duplicates("ApplNo")[["ApplNo", "market"]]


def strength_key(desc):
    # numbers in the description identify the strength: "AMLOD-BENAZ 5-10 MG CAP" -> "5|10"
    return desc.str.findall(r"\d+(?:\.\d+)?").str.join("|")


def load_nadac():
    cols = ["ndc", "ndc_description", "nadac_per_unit", "as_of_date", "otc",
            "classification_for_rate_setting", "pricing_unit"]
    n = pd.concat([pd.read_parquet(p, columns=cols) for p in sorted((RAW / "nadac").glob("*.parquet"))])
    n = n[n.otc == "N"].drop(columns="otc")
    n["cls"] = np.where(n.classification_for_rate_setting == "B", "B", "G")  # B-ANDA, G -> generic
    n["month"] = n.as_of_date.dt.to_period("M").dt.to_timestamp()
    return n


def map_descriptions(nadac, ndc_appl, appl_market):
    d = (nadac[["ndc", "ndc_description"]].drop_duplicates()
         .merge(ndc_appl, on="ndc", how="left").merge(appl_market, on="ApplNo", how="left"))
    votes = d.dropna(subset=["market"]).groupby(["ndc_description", "market"]).size().rename("v").reset_index()
    votes = votes.sort_values("v", ascending=False)
    share = votes.v / votes.groupby("ndc_description").v.transform("sum")
    # drop descriptions where mapped NDCs disagree a lot - usually a typo-level collision
    votes = votes[share >= 0.6].drop_duplicates("ndc_description")
    return votes.set_index("ndc_description").market


FORM_HINTS = [  # NADAC abbreviation -> word expected in the FDA dosage form
    (r"\bTAB", "TABLET"), (r"\bCAP", "CAPSULE"), (r"\bSOL|\bSOLN|\bSOLUTION", "SOLUTION"),
    (r"\bSUSP", "SUSPENSION"), (r"\bINJ|\bVIAL|\bSYRINGE|\bSYR\b|\bPEN\b", "INJECT"),
    (r"\bCREAM|\bCRM", "CREAM"), (r"\bOINT", "OINTMENT"), (r"\bGEL\b", "GEL"),
    (r"\bPATCH|\bFILM", "FILM"), (r"\bER\b|\bXR\b|\bXL\b|\bSR\b|\bLA\b|\b24HR", "EXTENDED"),
    (r"\bDR\b|\bEC\b", "DELAYED"), (r"\bODT\b", "DISINTEGRATING"), (r"\bCHEW", "CHEWABLE"),
    (r"\bDROP|\bOPHTH|\bEYE", "OPHTHALMIC"), (r"\bINH|\bHFA|\bDISKUS|\bAER", "INHAL"),
    (r"\bSPRAY|\bNASAL", "NASAL"),
]


def _form_score(desc, form):
    sc = 0
    for pat, word in FORM_HINTS:
        hit = re.search(pat, desc) is not None
        if hit and word in form:
            sc += 2
        elif hit != (word in form) and word in ("EXTENDED", "DELAYED", "DISINTEGRATING", "CHEWABLE", "INJECT"):
            sc -= 3   # ER vs IR, ODT vs plain etc. are different markets
    return sc


def name_fallback(nadac, desc_market, products):
    """For descriptions with no mapped NDC, match the leading name to an FDA
    brand name (brand rows) or ingredient (generic rows), using form words to
    pick between markets. Only unambiguous matches are kept."""
    todo = nadac.loc[~nadac.ndc_description.isin(desc_market.index),
                     ["ndc_description", "cls"]].drop_duplicates("ndc_description")
    todo["name"] = todo.ndc_description.str.extract(r"^([A-Z][A-Z \-/]*?)\s+\d")[0].str.strip()
    brands = products[products.ApplType == "NDA"].assign(name=lambda d: d.DrugName.str.upper().str.strip())
    by_brand = brands.groupby("name").market.unique()
    ingr_first = products.assign(name=products.ingredient.str.split().str[0])
    by_ingr = ingr_first.groupby("name").market.unique()

    found = {}
    for desc, cls, name in todo[["ndc_description", "cls", "name"]].itertuples(index=False):
        if not isinstance(name, str):
            continue
        cands = by_brand.get(name) if cls == "B" else by_ingr.get(name.split()[0])
        if cands is None:
            continue
        scored = sorted(((_form_score(desc, m.split(" | ")[1]), m) for m in cands), reverse=True)
        if scored[0][0] <= 0 and len(scored) > 1:
            continue
        if len(scored) > 1 and scored[0][0] == scored[1][0]:
            continue
        found[desc] = scored[0][1]
    return pd.Series(found, dtype=object)


def monthly_prices(nadac, desc_market):
    n = nadac.assign(market=nadac.ndc_description.map(desc_market)).dropna(subset=["market"])
    n["strength"] = strength_key(n.ndc_description)
    n["labeler"] = n.ndc.str[:5]
    g = n.groupby(["market", "strength", "cls", "month"])
    return g.agg(price=("nadac_per_unit", "median"), n_ndc=("ndc", "nunique"),
                 labelers=("labeler", lambda x: "|".join(sorted(set(x))))).reset_index()


def detect_launches(mp):
    first = mp.groupby(["market", "cls"]).month.min().unstack()
    first.columns = ["brand_first_seen", "generic_first_seen"]
    first = first.dropna()
    ok = ((first.generic_first_seen >= FIRST_NADAC_MONTH + pd.DateOffset(months=3))
          & (first.brand_first_seen <= first.generic_first_seen - pd.DateOffset(months=3)))
    return first[ok].rename(columns={"generic_first_seen": "launch"})


def outcomes(mp, launches):
    rows = []
    for market, L in launches.launch.items():
        m = mp[mp.market == market]
        t = ((m.month.dt.year - L.year) * 12 + (m.month.dt.month - L.month))
        m = m.assign(t=t)
        brand_pre = (m[(m.cls == "B") & m.t.between(-3, -1)]
                     .groupby("strength").price.median().rename("p0"))
        gen = m[(m.cls == "G") & m.t.between(0, 23)].join(brand_pre, on="strength").dropna(subset=["p0"])
        rec = {"market": market, "launch": L,
               "months_observed": (LAST_NADAC_MONTH.year - L.year) * 12 + LAST_NADAC_MONTH.month - L.month + 1}
        labs = m[(m.cls == "G") & m.t.between(0, 11)].labelers.str.split("|").explode()
        rec["n_comp_12m"] = labs.nunique()
        rec["n_comp_3m"] = m[(m.cls == "G") & m.t.between(0, 2)].labelers.str.split("|").explode().nunique()
        rec["brand_price_pre"] = brand_pre.median() if len(brand_pre) else np.nan
        if len(gen):
            gen = gen.assign(ratio=gen.price / gen.p0)
            by_t = gen.groupby("t").ratio.median()
            rec["r_avg12"] = by_t.loc[0:11].mean() if by_t.loc[0:11].size >= 6 else np.nan
            for k in (0, 2, 5, 11, 23):
                rec[f"r_m{k + 1}"] = by_t.get(k, np.nan)
            rec["strengths_matched"] = gen.strength.nunique()
        # what happened to the brand: price change 12 months on
        b12 = m[(m.cls == "B") & m.t.between(9, 11)].groupby("strength").price.median()
        if len(brand_pre) and len(b12):
            rec["brand_price_change_12m"] = (b12 / brand_pre).dropna().median() - 1
        rows.append(rec)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    products = load_products()
    nadac = load_nadac()
    desc_market = map_descriptions(nadac, ndc_to_application(), application_to_market(products))
    fb = name_fallback(nadac, desc_market, products)
    print(f"descriptions mapped via NDC: {len(desc_market):,}, via name fallback: {len(fb):,}")
    desc_market = pd.concat([desc_market, fb])
    cov = nadac.ndc_description.isin(desc_market.index)
    print(f"NADAC rows mapped to a market: {cov.mean():.1%}")

    mp = monthly_prices(nadac, desc_market)
    mp.to_parquet(OUT / "nadac_monthly.parquet", index=False)

    launches = detect_launches(mp)
    res = outcomes(mp, launches).merge(launches.reset_index(), on=["market", "launch"])
    res.to_parquet(OUT / "launches.parquet", index=False)
    print(f"{len(res)} launches detected; with price outcome: {res.r_avg12.notna().sum()}")
    print(res.groupby(res.launch.dt.year).agg(n=("market", "size"),
                                              med_comp=("n_comp_12m", "median"),
                                              med_r=("r_avg12", "median")).to_string())


if __name__ == "__main__":
    main()
