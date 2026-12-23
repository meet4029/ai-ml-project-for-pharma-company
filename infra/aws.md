# Running on AWS

Not deployed from here (it needs your AWS account). Everything below uses the
AWS CLI and costs a few dollars a month at most.

## 0. Budget alarm first
AWS Console → Billing → Budgets → create a $10/month cost budget with an email alert.

## 1. S3 bucket
```bash
aws s3 mb s3://<your-bucket> --region us-east-1
aws s3api put-public-access-block --bucket <your-bucket> \
  --public-access-block-configuration BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
```
Layout: `raw/` (downloads, parquet), `interim/`, `processed/`, `reports/`.

Upload the two FDA zips by hand (fda.gov blocks scripted downloads):
```bash
aws s3 cp data/raw/orange_book.zip s3://<your-bucket>/raw/
aws s3 cp data/raw/drugs_at_fda.zip s3://<your-bucket>/raw/
```

## 2. Container image (ECR)
```bash
aws ecr create-repository --repository-name generic-opportunity-model
aws ecr get-login-password | docker login --username AWS --password-stdin <acct>.dkr.ecr.us-east-1.amazonaws.com
docker build -t generic-opportunity-model .
docker tag generic-opportunity-model <acct>.dkr.ecr.us-east-1.amazonaws.com/generic-opportunity-model:latest
docker push <acct>.dkr.ecr.us-east-1.amazonaws.com/generic-opportunity-model:latest
```

## 3. Scheduled monthly run (ECS Fargate + EventBridge Scheduler)
- ECS cluster (Fargate), task definition: 2 vCPU / 8 GB, image from step 2,
  env var `S3_BUCKET=<your-bucket>`.
- Task role: `s3:GetObject`, `s3:PutObject`, `s3:ListBucket` on that bucket only.
- EventBridge Scheduler: `cron(0 6 15 * ? *)` (15th of each month, after NADAC
  and FDA monthly updates) → run the ECS task.

A run takes ~10 minutes; Fargate cost ≈ $0.05 per run.

## 4. Querying results with Athena (optional)
Create a Glue crawler over `s3://<your-bucket>/processed/` and query
`features` / `backtest_predictions` with SQL from the Athena console.
