"""Feature table: one row per generic launch, using only information that was
public at the decision date.

Decision date (cutoff) per launch:
    cutoff = min(launch - 12 months, DECISION_DATE of the backtest)
i.e. we decide roughly a year ahead, and in the backtest nothing after
1 Jan 2024 may be used.

Medicare Part D data for year Y is published around May of Y+2, so at a
cutoff in 2023 the newest usable year is 2021. For the earliest launches
(2014-2015) no Part D year was public yet; there we fall back to 2013 and say
so in the write-up (a real company would have IQVIA data instead).

Output: data/processed/features.parquet
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from gom.markets import load_products

ROOT = Path(__file__).resolve().parents[2]
INTERIM = ROOT / "data" / "interim"
OUT = ROOT / "data" / "processed"

DECISION_DATE = pd.Timestamp("2024-01-01")

# rough development + filing cost per ANDA, $M, by dosage form (industry rule of thumb)
DEV_COST = {"oral_solid": 1.5, "oral_liquid": 2.0, "topical": 3.0, "ophthalmic": 3.0,
            "injectable": 4.0, "nasal_inhaled": 8.0, "transdermal": 5.0, "other": 3.0}


def form_category(market):
    f = market.split(" | ")[1]
    if re.search(r"INHAL|NASAL", f):
        return "nasal_inhaled"
    if re.search(r"INJECT|INTRAVENOUS|SUBCUTANEOUS|INTRAMUSCULAR|IMPLANT", f):
        return "injectable"
    if "OPHTHALMIC" in f or "OTIC" in f:
        return "ophthalmic"
    if "TRANSDERMAL" in f:
        return "transdermal"
    if re.search(r"TOPICAL|VAGINAL|RECTAL|INTRA-ANAL", f):
        return "topical"
    if re.search(r"(TABLET|CAPSULE|PELLET|GRANULE|TROCHE|LOZENGE).*;ORAL", f):
        return "oral_solid"
    if "ORAL" in f:
        return "oral_liquid"
    return "other"


def _norm(s):
    return s.str.upper().str.replace(r"[^A-Z0-9 ]", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()


def load_partd():
    df = pd.concat([pd.read_parquet(p) for p in sorted((ROOT / "data/raw/partd_geo").glob("partd_national_*.parquet"))])
    for c in ["Tot_Drug_Cst", "Tot_Clms", "Tot_Benes", "Tot_30day_Fills"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["name"] = _norm(df.Brnd_Name)
    return df


def market_spend(products, partd, mp):
    """yearly Medicare spend on each market's brand(s)"""
    nda = products[products.ApplType == "NDA"].assign(name=lambda d: _norm(d.DrugName))
    nm = nda[["name", "market"]].drop_duplicates()
    # Part D doesn't split a brand by dosage form, so a brand name used for
    # several markets (tablet + oral solution...) is credited to the market
    # with the most brand price records in NADAC - the main product
    presence = mp[mp.cls == "B"].groupby("market").n_ndc.sum().rename("presence")
    nm = nm.join(presence, on="market").fillna({"presence": 0})
    nm = nm.sort_values("presence", ascending=False).drop_duplicates("name")
    s = partd.merge(nm[["name", "market"]], on="name")
    agg = s.groupby(["market", "year"]).agg(spend=("Tot_Drug_Cst", "sum"), claims=("Tot_Clms", "sum"),
                                            benes=("Tot_Benes", "sum"))
    flags = s.groupby("market")[["Opioid_Drug_Flag", "Antbtc_Drug_Flag", "Antpsyct_Drug_Flag"]].agg(
        lambda x: int((x == "Y").any()))
    # label each market by its best-selling brand name (for tables)
    top = s.groupby(["market", "Brnd_Name"]).Tot_Drug_Cst.sum().reset_index()
    flags["main_brand"] = top.sort_values("Tot_Drug_Cst").drop_duplicates("market", keep="last").set_index("market").Brnd_Name
    return agg, flags


def partd_year_available(cutoff):
    y = cutoff.year - 2 if cutoff.month >= 6 else cutoff.year - 3
    return max(y, 2013)


def anda_history(products):
    a = products[products.ApplType == "ANDA"].groupby(["market", "ApplNo"]).agg(
        sponsor=("SponsorName", "first"), approved=("approved", "min"), tentative=("tentative", "min"))
    return a.reset_index()


def build(launches, decision_date=DECISION_DATE):
    products = load_products()
    markets = pd.read_parquet(INTERIM / "markets.parquet")
    mp = pd.read_parquet(INTERIM / "nadac_monthly.parquet")
    partd = load_partd()
    spend, flags = market_spend(products, partd, mp)
    anda = anda_history(products)
    nda_holders = products[products.ApplType == "NDA"].groupby("market").SponsorName.nunique()

    df = launches.merge(markets, on="market", how="left")
    df["cutoff"] = [min(l - pd.DateOffset(months=12), decision_date) for l in df.launch]
    rows = []
    for r in df.itertuples():
        c = r.cutoff
        f = {"market": r.market}
        y = partd_year_available(c)
        f["feat_year"] = y
        for k, yy in (("", y), ("_prev", y - 1)):
            v = spend.loc[(r.market, yy)] if (r.market, yy) in spend.index else None
            f["spend" + k] = v["spend"] if v is not None else np.nan
            f["claims" + k] = v["claims"] if v is not None else np.nan
            f["benes" + k] = v["benes"] if v is not None else np.nan
        # realised market size: brand spend the year before launch (used to score
        # outcomes only, never as a model input)
        yl = r.launch.year - 1
        f["spend_launch_m1"] = spend.loc[(r.market, yl), "spend"] if (r.market, yl) in spend.index else np.nan

        a = anda[anda.market == r.market]
        f["n_anda_approved"] = a[a.approved < c].sponsor.nunique()
        f["n_anda_tentative"] = a[(a.tentative < c) & ~(a.approved < c)].sponsor.nunique()
        f["yrs_since_first_anda"] = (c - a.approved.min()).days / 365.25 if a.approved.notna().any() else np.nan
        f["brand_age_yrs"] = (c - r.brand_approved).days / 365.25 if pd.notna(r.brand_approved) else np.nan

        b = mp[(mp.market == r.market) & (mp.cls == "B") & (mp.month < c) & (mp.month >= c - pd.DateOffset(months=3))]
        f["brand_unit_price"] = b.price.median() if len(b) else np.nan
        f["n_brand_ndc"] = b.n_ndc.max() if len(b) else np.nan
        # anyone already selling a "generic" priced product at cutoff (authorized generic etc.)
        g = mp[(mp.market == r.market) & (mp.cls == "G") & (mp.month < c)]
        f["generic_priced_before"] = int(len(g) > 0)
        rows.append(f)
    feats = pd.DataFrame(rows)
    df = df.merge(feats, on="market")

    df["form_cat"] = df.market.map(form_category)
    df["route"] = df.market.str.split(";").str[-1]
    df["is_combo"] = df.market.str.split(" | ").str[0].str.contains(";").astype(int)
    df["n_nda_holders"] = df.market.map(nda_holders).fillna(1)
    df = df.join(flags, on="market")
    df["log_spend"] = np.log1p(df.spend)
    df["log_claims"] = np.log1p(df.claims)
    df["log_benes"] = np.log1p(df.benes)
    df["spend_growth"] = df.spend / df.spend_prev - 1
    df["log_cost_per_claim"] = np.log1p(df.spend / df.claims)
    df["log_brand_unit_price"] = np.log1p(df.brand_unit_price)
    df["dev_cost_m"] = df.form_cat.map(DEV_COST)
    return df


def clean(launches):
    """the launches we trust enough to learn from / score"""
    L = launches.merge(pd.read_parquet(INTERIM / "markets.parquet")[["market", "first_generic"]], on="market")
    lag = (L.launch - L.first_generic).dt.days / 365.25
    keep = (lag.between(-0.25, 8) & L.r_avg12.notna() & (L.months_observed >= 12)
            & (L.r_avg12 > 0) & (L.r_avg12 < 1.5))
    return launches[keep.values]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    launches = pd.read_parquet(INTERIM / "launches.parquet")
    L = clean(launches)
    df = build(L)
    df = df[df.spend.notna() & df.spend_launch_m1.notna()]
    df.to_parquet(OUT / "features.parquet", index=False)
    print(f"launches: {len(launches)} detected, {len(L)} clean, {len(df)} with Medicare spend")
    print(df.groupby(df.launch.dt.year).size().to_string())


if __name__ == "__main__":
    main()
