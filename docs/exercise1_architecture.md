# Exercise 1A — Architecture for Disability Claims Prediction

## Problem Statement

Deploy the disability claims prediction model so that it ingests monthly extract data from the group-scheme administration system, scores every active member, stores predictions, and surfaces results through an API and dashboard. The organisation runs Microsoft Fabric as its analytics platform and uses AWS for ML model serving.

## Architecture Overview

```
┌───────────────┐
│ Admin System  │── monthly CSV
│ (on-prem /    │
│  SFTP)        │
└──────┬────────┘
       │
       ▼
┌──────────────────────────────────────────────────────┐
│                 MICROSOFT FABRIC                      │
│                                                       │
│  ┌────────────┐    ┌──────────────┐    ┌───────────┐ │
│  │ Data       │    │ Lakehouse    │    │ Notebook   │ │
│  │ Factory    │───▶│ (OneLake)    │───▶│ (Spark)    │ │
│  │ Pipeline   │    │ Bronze/Silver│    │ Feature    │ │
│  └────────────┘    └──────────────┘    │ Engineering│ │
│                                        └─────┬─────┘ │
│                                              │        │
│  ┌──────────────┐    ┌────────────────┐      │        │
│  │ Power BI     │◀───│ SQL Analytics  │      │        │
│  │ Dashboard    │    │ Endpoint       │      │        │
│  │ (risk bands, │    │ (prediction    │      │        │
│  │  trends)     │    │  history)      │      │        │
│  └──────────────┘    └────────────────┘      │        │
│                                              │        │
└──────────────────────────────────────────────┼────────┘
                                               │
                              Feature Parquet  │
                              via OneLake      │
                              shortcut / S3    │
                                               ▼
                    ┌──────────────────────────────────────┐
                    │              AWS                      │
                    │                                       │
                    │  ┌──────────────┐  ┌───────────────┐ │
                    │  │ S3           │  │ SageMaker     │ │
                    │  │ (features/)  │──▶ Batch Transform│ │
                    │  │              │  │ (scoring)     │ │
                    │  └──────────────┘  └──────┬────────┘ │
                    │                           │          │
                    │  ┌──────────────┐  ┌──────▼────────┐ │
                    │  │ CloudWatch   │  │ S3 (scores/)  │ │
                    │  │ (alerts,     │  │               │ │
                    │  │  metrics)    │  └───────────────┘ │
                    │  └──────────────┘                    │
                    │                                       │
                    └──────────────────────────────────────┘
                              │
                    Scores written back
                    to Fabric Lakehouse
                    via Data Factory
```

## Why Hybrid?

Momentum Corporate already runs Microsoft Fabric for enterprise analytics and Power BI for business reporting. The actuarial and underwriting teams consume dashboards there. Moving all reporting to AWS would force those teams onto unfamiliar tooling with no real payoff.

AWS earns its place on the ML serving side. SageMaker's Model Registry, Batch Transform, and endpoint infrastructure are more mature than Fabric's ML capabilities for production-grade model deployment. The split keeps each platform doing what it does well.

## Component Breakdown

### Data Ingestion — Fabric Data Factory

The admin system drops a monthly CSV via SFTP or a shared file location. A Fabric Data Factory pipeline picks up the file, validates the schema (column names, row count, no gross corruption), and lands it in the Bronze layer of a Fabric Lakehouse on OneLake.

Failed validations write an error row to a monitoring table and send an alert through Microsoft Teams (via a Logic App or Power Automate flow). The raw file is preserved as-is in Bronze for audit purposes.

### Feature Engineering — Fabric Spark Notebook

A scheduled Fabric notebook reads the Bronze data and applies the same cleaning and encoding logic used during training: strip-and-convert Salary strings, cap Age outliers, impute missing values, frequency-encode Scheme_Code, one-hot encode low-cardinality categoricals.

The notebook writes the cleaned feature matrix to the Silver layer as Delta tables (Parquet-backed). Keeping the feature pipeline in a Fabric notebook rather than a separate Glue job means the data science team can iterate on features without leaving the platform they already use for exploration.

The key constraint: the notebook must run the identical `data_processing.py` logic used during model training. Packaging that module as a `.whl` file and installing it in the Fabric environment prevents training-serving skew.

### Cross-Cloud Data Transfer — OneLake to S3

The feature Parquet files need to reach AWS for scoring. Two options:

| Approach | Mechanism | Latency |
|---|---|---|
| **OneLake shortcut to ADLS Gen2 + S3 sync** | Fabric writes to OneLake, which backs to ADLS Gen2. An Azure Data Factory pipeline (or azcopy cron job) syncs the relevant path to an S3 bucket. | Minutes |
| **Fabric Data Factory → S3 directly** | Data Factory has an S3 connector. A pipeline step copies the Silver Parquet to `s3://bucket/features/YYYY-MM/` after the notebook completes. | Minutes |

The second option is simpler. The first gives more flexibility if other AWS services need to read from ADLS directly.

### Model Scoring — SageMaker Batch Transform

SageMaker Batch Transform picks up the feature Parquet from S3, loads the latest approved model artifact from the SageMaker Model Registry, scores the full member population, and writes predictions to `s3://bucket/scores/YYYY-MM/`.

Batch Transform suits this use case better than a real-time endpoint: scoring runs once a month on the full population, so there is no need to keep an endpoint warm continuously. If the business later requires on-demand scoring (new joiners between monthly runs), a SageMaker real-time endpoint behind API Gateway can run alongside the batch path.

### Scores Back to Fabric — Prediction Storage

After scoring completes, a Data Factory pipeline copies the prediction output from S3 back into the Fabric Lakehouse (Gold layer). The Gold table schema tracks:

- `member_id`, `score_date`, `predicted_probability`, `risk_band`, `model_version`

A SQL Analytics Endpoint on the Lakehouse makes this table queryable by Power BI and by any internal application that speaks SQL (JDBC/ODBC).

### Dashboard — Power BI

A Power BI report connected to the SQL Analytics Endpoint provides:

- **Current risk-band distribution**: bar chart of members per risk tier, filterable by scheme, industry, province.
- **Trend over time**: line chart of monthly average predicted probability and claim rate by risk band.
- **Member lookup**: table view where an underwriter can search by member ID and see the latest score, historical scores, and key risk factors.
- **Data-quality summary**: row counts, null rates, PSI values from the latest run.

Power BI is where the actuarial and underwriting teams already work. Using it avoids the adoption overhead of standing up a separate dashboard (e.g., QuickSight on AWS).

### Monitoring

Monitoring splits across both platforms:

**Fabric side (data quality):**
- Data Factory pipeline success/failure alerts via Teams.
- Null-rate and row-count checks in the Spark notebook, written to a monitoring Delta table.
- PSI per feature comparing the current month's data to the training distribution. Alert if any feature crosses 0.25.

**AWS side (model and infrastructure):**
- CloudWatch metrics: Batch Transform job duration, prediction distribution (mean, std, percentiles).
- CloudWatch Alarms trigger SNS notifications when the monthly scoring job fails, prediction distribution shifts beyond a threshold, or the S3 sync from Fabric doesn't arrive by the expected time.
- SageMaker Model Monitor can run a scheduled data-quality or model-quality check on the prediction output.

## Cost and Risk Trade-offs

| Decision | Trade-off |
|---|---|
| Feature engineering in Fabric vs. AWS Glue | Fabric keeps the data team on a single platform for EDA and feature work. Glue would add operational overhead for a team that doesn't otherwise use AWS for data engineering. The cost is cross-cloud data transfer for the feature Parquet. |
| Batch Transform vs. real-time endpoint | Batch is cheaper (~90% cost reduction) for monthly bulk scoring. Adds latency for ad-hoc requests, but those are rare in this use case. |
| Power BI vs. QuickSight | Power BI is already adopted. QuickSight would require new licences and training. |
| Cross-cloud data movement | Adds latency (a few minutes) and a failure point. Mitigated by retry logic in Data Factory and an alerting pipeline if the S3 file doesn't arrive on schedule. |
| Single-model scoring vs. champion-challenger | Start with a single model. Once the pipeline matures, run a challenger model in shadow mode (scoring but not surfacing results) to evaluate new models without risk. |
