"""Download the raw public datasets and (optionally) push them to S3.

Usage:
    python -m gom.ingest                       # everything, local only
    python -m gom.ingest --only nadac --years 2022 2023
    python -m gom.ingest --s3-bucket my-bucket # also upload to s3://my-bucket/raw/...

Files that already exist locally are skipped, so it's safe to re-run.
"""
import argparse
import logging
import zipfile
from pathlib import Path

import pandas as pd
import requests
import yaml

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
CFG = yaml.safe_load(open(ROOT / "config" / "sources.yaml"))

log = logging.getLogger("ingest")


def _get(url, dest, force=False):
    if dest.exists() and not force:
        log.info("skip %s (exists)", dest.name)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("downloading %s", url)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.rename(dest)
    return dest


def fda(force=False):
    # fda.gov blocks scripted downloads, so these two zips are fetched by hand
    # (open the link in a browser) and saved as data/raw/<name>.zip
    for name, url in CFG["fda"].items():
        z = RAW / f"{name}.zip"
        if not z.exists():
            log.warning("missing %s - download %s in a browser and save it there", z, url)
            continue
        out = RAW / name
        out.mkdir(exist_ok=True)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(out)


def partd(force=False, years=None):
    for yr, url in CFG["cms"]["partd_geo"].items():
        if years and yr not in years:
            continue
        csv = _get(url, RAW / "partd_geo" / f"partd_geo_{yr}.csv", force)
        # the State rows are 97% of the file and we don't use them
        pq = RAW / "partd_geo" / f"partd_national_{yr}.parquet"
        if not pq.exists() or force:
            df = pd.read_csv(csv, dtype=str, low_memory=False)
            df = df[df["Prscrbr_Geo_Lvl"] == "National"]
            df["year"] = yr
            df.to_parquet(pq, index=False)
    _get(CFG["cms"]["partd_spending"], RAW / "partd_spending_2020_2024.csv", force)


def nadac(force=False, years=None):
    for yr, ds_id in CFG["medicaid"]["nadac_ids"].items():
        if years and yr not in years:
            continue
        pq = RAW / "nadac" / f"nadac_{yr}.parquet"
        if pq.exists() and not force:
            log.info("skip %s (exists)", pq.name)
            continue
        url = CFG["medicaid"]["nadac_download"].format(dataset_id=ds_id)
        csv = _get(url, RAW / "nadac" / f"nadac_{yr}.csv", force=True)
        df = pd.read_csv(csv, dtype={"NDC": str}, low_memory=False)
        df.columns = [c.lower().replace(" ", "_") for c in df.columns]
        df["ndc"] = df["ndc"].str.zfill(11)
        for c in ["effective_date", "as_of_date", "corresponding_generic_drug_effective_date"]:
            df[c] = pd.to_datetime(df[c], format="%m/%d/%Y", errors="coerce")
        # 2013-2014 files mix "Explanation Code" types, keep it as text
        df["explanation_code"] = df["explanation_code"].astype(str)
        df.to_parquet(pq, index=False)
        csv.unlink()  # parquet is ~8x smaller


def upload_to_s3(bucket, prefix="raw"):
    import boto3

    s3 = boto3.client("s3")
    for p in RAW.rglob("*"):
        if p.is_file() and p.suffix in {".parquet", ".txt", ".csv"}:
            key = f"{prefix}/{p.relative_to(RAW).as_posix()}"
            log.info("s3://%s/%s", bucket, key)
            s3.upload_file(str(p), bucket, key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["fda", "partd", "nadac"])
    ap.add_argument("--years", nargs="*", type=int)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--s3-bucket")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    if a.only in (None, "fda"):
        fda(a.force)
    if a.only in (None, "partd"):
        partd(a.force, a.years)
    if a.only in (None, "nadac"):
        nadac(a.force, a.years)
    if a.s3_bucket:
        upload_to_s3(a.s3_bucket)


if __name__ == "__main__":
    main()
