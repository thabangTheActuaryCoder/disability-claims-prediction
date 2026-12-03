# Exercise 1A — Solution Architecture

## Current State

The prototype runs manually in a Fabric notebook, reads from a Fabric Lakehouse, and writes CSV outputs. No monitoring, CI/CD, deployment process, governance framework, or retraining strategy exists. The business wants this in production within six months.

## 1. AWS Production Architecture

The prototype already lives in Microsoft Fabric — the data team runs notebooks there, and the Lakehouse holds the source data. Rather than migrate everything to AWS and force the team onto unfamiliar tooling, the architecture keeps Fabric for what it already does well (data ingestion, feature engineering, dashboards) and adds AWS for what Fabric lacks (production-grade model serving, model registry, infrastructure monitoring).

### 1a. High-Level Architecture Diagram

```
DATA LAYER (Microsoft Fabric)                    ML SERVING LAYER (AWS)
┌─────────────────────────────────┐              ┌─────────────────────────────────┐
│                                 │              │                                 │
│  Admin System ──► Data Factory  │              │  S3 (features/)                 │
│                   Pipeline      │              │       │                         │
│                      │          │              │       ▼                         │
│                      ▼          │              │  SageMaker Batch Transform      │
│              Lakehouse (OneLake)│              │  (monthly scoring)              │
│              ┌────────────────┐ │              │       │                         │
│              │ Bronze (raw)   │ │              │       ▼                         │
│              │ Silver (clean) │─┼── Parquet ──►│  S3 (scores/)                   │
│              │ Gold (scores)  │◄┼── scores ───│       │                         │
│              └────────────────┘ │              │       ▼                         │
│                      │          │              │  SageMaker Model Registry       │
│                      ▼          │              │  (versioned artifacts)          │
│              Spark Notebook     │              │                                 │
│              (feature eng.)     │              │  CloudWatch                     │
│                      │          │              │  (alerts, drift metrics)        │
│                      ▼          │              │                                 │
│              Power BI           │              │  [Optional] API Gateway +       │
│              (dashboards)       │              │  SageMaker Endpoint             │
│                                 │              │  (on-demand scoring)            │
└─────────────────────────────────┘              └─────────────────────────────────┘
```

**Data flow:**

1. Admin system drops a monthly CSV. A Fabric Data Factory pipeline validates the schema and lands it in the Lakehouse Bronze layer.
2. A scheduled Spark notebook applies the same cleaning and encoding used during training (packaged as a `.whl` to prevent training-serving skew). Output goes to Silver as Delta/Parquet.
3. Data Factory copies the feature Parquet to an S3 bucket via its native S3 connector.
4. SageMaker Batch Transform loads the latest approved model from the Model Registry, scores the full population, writes predictions to S3.
5. Data Factory copies scores back into the Lakehouse Gold layer.
6. Power BI reads the Gold layer through a SQL Analytics Endpoint. Underwriters and actuaries see risk bands, trends, and member-level scores.

### 1b. Risks, Trade-offs, Cost Implications, and Deployment Recommendations

**Risks**

| Risk | Impact | Mitigation |
|---|---|---|
| Cross-cloud data transfer failure | Scoring doesn't run; stale predictions served to business | Retry logic in Data Factory with dead-letter alerting via Teams. CloudWatch alarm if S3 feature file doesn't arrive by expected time. |
| Training-serving skew | Model scores on features computed differently from training, producing silently wrong predictions | Package `data_processing.py` as a versioned `.whl`. Tag it with the same Git SHA as the model artifact. Pipeline refuses to score if versions don't match. |
| Fabric Lakehouse availability | If OneLake goes down, the entire data layer is unavailable | The monthly scoring cadence provides a natural buffer — a few hours of downtime is tolerable. For tighter SLAs, replicate the Silver Parquet to S3 on write. |
| Model artifact corruption or swap | Wrong model scores the population, undetected | Batch Transform logs the model version. CloudWatch alarm compares the logged version against the latest "Approved" in the registry. |
| Regulatory and compliance exposure | Insurance models face actuarial and regulatory scrutiny; an ungoverned model creates audit risk | Model Registry enforces approval gating. Model cards stored alongside artifacts. Fairness checks automated in the evaluation pipeline. |

**Trade-offs**

| Decision | What you gain | What you give up |
|---|---|---|
| Fabric for data + AWS for ML | Data team stays on familiar tooling; AWS brings mature model serving | Cross-cloud data movement adds latency and a failure point |
| Batch Transform over real-time endpoint | ~90% cost reduction; simpler ops for monthly bulk scoring | No sub-second scoring for ad-hoc requests (new joiners between monthly runs) |
| Power BI over QuickSight | No new licences or training; actuaries already use Power BI | Tighter coupling to Microsoft ecosystem |
| Delta/Parquet in Lakehouse over RDS | Schema evolution, time travel, no database management | SQL queries are slightly slower than a tuned PostgreSQL instance for point lookups |

**Cost implications**

- **SageMaker Batch Transform**: pay only for the compute during the monthly scoring run. For 100k rows with a small model, this is a few dollars per run on an `ml.m5.xlarge` instance.
- **S3 storage**: negligible — a few hundred MB of Parquet per month.
- **Data Factory S3 connector**: charged per activity run and per data movement volume. For a monthly batch of <1 GB, this is under $1/month.
- **CloudWatch**: custom metrics and alarms are low-cost at this scale.
- **The expensive part is not compute — it's engineering time.** Building the pipeline, testing it, and getting governance approval will consume most of the six-month budget. The architecture deliberately keeps the number of moving parts low to reduce that cost.

**Deployment recommendations**

- **Phase 1 (months 1–3)**: Stand up the batch pipeline end-to-end. Automate the Fabric notebook, the S3 transfer, the Batch Transform job, and the scores-back-to-Fabric loop. Get one clean monthly run working.
- **Phase 2 (months 3–5)**: Add monitoring (CloudWatch alarms, PSI drift checks, prediction distribution tracking). Wire up the Model Registry with approval gating. Run the first governed model promotion.
- **Phase 3 (month 5–6)**: Add the CI/CD pipeline (GitHub Actions), automated testing, and the governance documentation package. If the business needs on-demand scoring, stand up a SageMaker real-time endpoint behind API Gateway alongside the batch path.
