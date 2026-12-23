# Runs the full pipeline + notebook and pushes results to S3.
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt ipykernel==6.28.0 nbconvert==7.14.0 awscli==1.32.11
COPY config config
COPY src src
COPY notebooks notebooks
COPY infra/run_pipeline.sh .
ENV PYTHONPATH=/app/src
CMD ["bash", "run_pipeline.sh"]
