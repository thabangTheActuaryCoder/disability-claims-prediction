# Exercise 1A — AWS Architecture for Disability Claims Prediction

## Problem Statement

Deploy the disability claims prediction model so that it ingests monthly extract data from the group-scheme administration system, scores every active member, stores predictions, and surfaces results through an internal API and dashboard.

## Architecture Overview

```
┌───────────────┐      ┌──────────────┐      ┌─────────────────────┐
│ Admin System  │─CSV──▶│  S3 (raw/)   │─────▶│ AWS Glue / Lambda   │
│ (monthly      │      │  Landing     │      │ (clean, validate,   │
│  extract)     │      │  Bucket      │      │  feature-engineer)  │
└───────────────┘      └──────────────┘      └─────────┬───────────┘
                                                       │
                                                       ▼
                                              ┌────────────────┐
                                              │ S3 (features/) │
                                              │ Processed data │
                                              └───────┬────────┘
                                                      │
                                              ┌───────▼────────┐
                                              │ SageMaker      │
                                              │ Batch Transform│
                                              │ (scoring)      │
                                              └───────┬────────┘
                                                      │
                              ┌────────────────────────┼──────────────┐
                              ▼                        ▼              ▼
                       ┌────────────┐         ┌──────────────┐ ┌───────────┐
                       │ S3         │         │ RDS/Redshift │ │ CloudWatch│
                       │ (scores/)  │         │ (predictions │ │ (metrics, │
                       │            │         │  + history)  │ │  alerts)  │
                       └────────────┘         └──────┬───────┘ └───────────┘
                                                     │
                                              ┌──────▼───────┐
                                              │ API Gateway + │
                                              │ Lambda        │
                                              │ (lookup API)  │
                                              └──────┬────────┘
                                                     │
                                              ┌──────▼───────┐
                                              │ Internal     │
                                              │ Dashboard    │
                                              │ (QuickSight) │
                                              └──────────────┘
```

## Component Breakdown

### Data Ingestion

The administration system drops a monthly CSV extract onto an S3 landing bucket (encrypted at rest with SSE-S3). An EventBridge rule triggers a Lambda function that validates the file schema — column names, row count sanity check, no gross corruption — before moving it to `s3://bucket/raw/YYYY-MM/`. Failed validations write to a dead-letter queue and page the on-call engineer.

### Feature Engineering

An AWS Glue job (or a Step Functions orchestration calling Lambda) reads the raw CSV, applies the same cleaning and encoding pipeline used during training: strip-and-convert Salary strings, cap Age outliers, impute missing values, frequency-encode Scheme_Code, one-hot encode low-cardinality categoricals. The resulting feature matrix lands in `s3://bucket/features/YYYY-MM/` as Parquet for efficient downstream reads.

Keeping the feature pipeline in code (the same `data_processing.py` logic, packaged as a Glue Python-shell script or Lambda layer) prevents training–serving skew.

### Model Scoring

SageMaker Batch Transform picks up the feature Parquet, loads the latest approved model artifact from the SageMaker Model Registry, scores the full member population, and writes predictions to `s3://bucket/scores/YYYY-MM/`. Batch transform suits this use case better than a real-time endpoint: scoring runs once per month on the full population, so there is no need to keep an endpoint warm 24/7.

If the business later requires on-demand scoring (e.g., for new joiners between monthly runs), a SageMaker real-time endpoint behind API Gateway can be stood up alongside the batch path.

### Prediction Storage

Scores are loaded into an RDS PostgreSQL instance (or Redshift, depending on query patterns) with a schema that tracks:

- `member_id`, `score_date`, `predicted_probability`, `risk_band`, `model_version`

This historical table supports trend analysis, back-testing, and audit trails.

### Serving Layer

An API Gateway + Lambda function exposes a lookup endpoint:

```
GET /api/v1/predictions/{member_id}?date=2026-06
```

Returns the member's latest predicted probability and risk band. Access is restricted by IAM roles and API keys to authorised internal consumers.

### Monitoring

CloudWatch captures:

- **Pipeline metrics**: Glue job duration, row counts in vs. out, any schema-validation failures.
- **Model metrics**: Distribution of predicted probabilities per batch (monitor for drift), fraction of predictions in each risk band.
- **Infrastructure metrics**: Lambda invocation errors, API Gateway latency, S3 put/get failures.

CloudWatch Alarms trigger SNS notifications when:

- The monthly scoring job fails to complete.
- Prediction distribution deviates by more than a configurable threshold from the training distribution (population stability index).
- API error rate exceeds 1%.

## Cost and Risk Trade-offs

| Decision | Trade-off |
|---|---|
| Batch Transform vs. real-time endpoint | Batch is cheaper (~90% cost reduction) for monthly bulk scoring, but adds latency for ad-hoc requests. |
| Glue vs. Lambda for feature engineering | Glue handles larger datasets and has built-in Spark, but Lambda is simpler for a 100k-row CSV. If the data grows past a few million rows, Glue pays for itself. |
| RDS vs. Redshift for prediction storage | RDS is simpler and cheaper for point lookups; Redshift makes sense if analysts need to run heavy analytical queries across historical predictions. |
| Single-model scoring vs. champion–challenger | Starting with a single model keeps things simple. Once the pipeline matures, running a challenger model in shadow mode (scoring but not surfacing results) lets you evaluate new models without risk. |
