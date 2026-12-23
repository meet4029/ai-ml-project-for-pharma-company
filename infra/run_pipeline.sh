#!/usr/bin/env bash
# Monthly refresh: pull raw data, rebuild tables, re-run the notebook, push to S3.
# Needs env var S3_BUCKET. The two FDA zips must already be in s3://$S3_BUCKET/raw/
# (fda.gov blocks scripted downloads - upload them by hand once a month).
set -euo pipefail
mkdir -p data/raw
aws s3 cp "s3://$S3_BUCKET/raw/orange_book.zip" data/raw/
aws s3 cp "s3://$S3_BUCKET/raw/drugs_at_fda.zip" data/raw/
curl -sS -o data/raw/openfda_ndc.json.zip https://download.open.fda.gov/drug/ndc/drug-ndc-0001-of-0001.json.zip
mkdir -p data/raw/openfda && python -c "import zipfile; zipfile.ZipFile('data/raw/openfda_ndc.json.zip').extractall('data/raw/openfda')"
python -m gom.ingest --s3-bucket "$S3_BUCKET"
python -m gom.markets
python -m gom.launches
python -m gom.features
cd notebooks && jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 generic_launch_opportunity.ipynb && cd ..
aws s3 sync data/interim   "s3://$S3_BUCKET/interim/"
aws s3 sync data/processed "s3://$S3_BUCKET/processed/"
aws s3 sync reports        "s3://$S3_BUCKET/reports/" --exclude "*.html"
aws s3 cp notebooks/generic_launch_opportunity.ipynb "s3://$S3_BUCKET/reports/"
