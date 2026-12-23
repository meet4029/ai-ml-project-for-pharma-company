"""Build the market table from Drugs@FDA.

A "market" here = active ingredient + dosage form/route, e.g.
"APIXABAN | TABLET;ORAL". Strengths are lumped together because a generic
company normally files for all strengths of a product at once.

For every market that has a brand (NDA) we work out:
  - when the brand was first approved
  - when the first generic (ANDA) was approved, if ever
  - how many generic sponsors were approved within 6/12/24 months of that
  - how many tentative approvals were sitting there before first entry
    (a decent hint of how crowded the launch will be)

Output: data/interim/markets.parquet
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "raw" / "drugs_at_fda"
OUT = ROOT / "data" / "interim"


def _read(name):
    # a handful of rows have stray tabs/quotes, hence on_bad_lines
    return pd.read_csv(SRC / name, sep="\t", dtype=str, encoding="latin1",
                       on_bad_lines="skip", quoting=3)


def norm_ingredient(s):
    # "Atorvastatin Calcium" and "ATORVASTATIN CALCIUM " should match.
    # Salt forms are kept on purpose for now - stripping them merges markets
    # that FDA treats as different (e.g. metoprolol tartrate vs succinate).
    return s.str.upper().str.replace(r"\s+", " ", regex=True).str.strip()


def load_products():
    apps = _read("Applications.txt")
    prods = _read("Products.txt")
    subs = _read("Submissions.txt")

    orig = subs[subs.SubmissionType == "ORIG"].copy()
    orig["date"] = pd.to_datetime(orig.SubmissionStatusDate, errors="coerce")
    # AP = approved, TA = tentative approval (approvable but blocked by patent/exclusivity)
    first_ap = orig[orig.SubmissionStatus == "AP"].groupby("ApplNo").date.min().rename("approved")
    first_ta = orig[orig.SubmissionStatus == "TA"].groupby("ApplNo").date.min().rename("tentative")

    df = (prods.merge(apps[["ApplNo", "ApplType", "SponsorName"]], on="ApplNo")
               .join(first_ap, on="ApplNo").join(first_ta, on="ApplNo"))
    df["ingredient"] = norm_ingredient(df.ActiveIngredient)
    # FDA is inconsistent: "CAPSULE; ORAL" vs "CAPSULE;ORAL"
    df["form"] = df.Form.str.upper().str.replace(r"\s*;\s*", ";", regex=True).str.strip()
    df["market"] = df.ingredient + " | " + df.form
    return df[df.ApplType.isin(["NDA", "ANDA"])]


def build_markets(df):
    nda = df[df.ApplType == "NDA"]
    anda = df[df.ApplType == "ANDA"]

    brand = nda.groupby("market").agg(
        brand_names=("DrugName", lambda x: "; ".join(sorted(set(x)))),
        brand_sponsor=("SponsorName", "first"),
        brand_approved=("approved", "min"),
        n_strengths=("Strength", "nunique"),
    )

    # one row per ANDA application (several product rows per application)
    a = anda.groupby(["market", "ApplNo"]).agg(
        sponsor=("SponsorName", "first"), approved=("approved", "min"),
        tentative=("tentative", "min")).reset_index()

    entry = a.groupby("market").approved.min().rename("first_generic")
    m = brand.join(entry, how="left")

    a = a.join(m.first_generic, on="market")
    a["months_after"] = (a.approved - a.first_generic).dt.days / 30.44
    for k in (6, 12, 24):
        m[f"n_generics_{k}m"] = (a[a.months_after <= k].groupby("market").sponsor.nunique()
                                 .reindex(m.index).fillna(0).astype(int))
    # ANDAs that got a tentative approval before the market opened = queued competitors
    queued = a[a.tentative.notna() & (a.tentative < a.first_generic)]
    m["n_tentative_before_entry"] = (queued.groupby("market").sponsor.nunique()
                                     .reindex(m.index).fillna(0).astype(int))
    m["n_generic_sponsors_total"] = a.groupby("market").sponsor.nunique().reindex(m.index).fillna(0).astype(int)
    m["route"] = m.index.str.split(";").str[-1].str.strip()
    m["form_only"] = m.index.str.split(" \\| ").str[1].str.split(";").str[0]
    return m.reset_index()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = build_markets(load_products())
    m.to_parquet(OUT / "markets.parquet", index=False)

    opened = m[m.first_generic.notna()]
    print(f"{len(m):,} brand markets, {len(opened):,} have seen generic entry")
    yr = opened.first_generic.dt.year
    print("\nfirst-generic entries per year (2014+), median # generics at 12m:")
    print(opened[yr >= 2014].groupby(yr).agg(entries=("market", "size"),
                                             med_generics_12m=("n_generics_12m", "median")).to_string())


if __name__ == "__main__":
    main()
