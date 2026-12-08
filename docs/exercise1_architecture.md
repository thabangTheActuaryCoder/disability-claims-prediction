# Exercise 1A — Solution Architecture

*10-minute executive discussion — structured for both technical and non-technical audiences.*

---

## The Problem

The prototype runs manually in a Fabric notebook, reads from a Lakehouse, and writes CSV outputs. No monitoring, CI/CD, governance, or retraining strategy exists. The business wants this scoring 100,000 disability insurance members in production within six months — with audit trail, approval gates, and drift detection that satisfy actuarial governance.

## Why a Hybrid Architecture

The data team already works in Microsoft Fabric. The Lakehouse holds the source data, actuaries query it daily, and Power BI dashboards run against it. Migrating everything to AWS would force the team onto unfamiliar tooling, duplicate data infrastructure, and add months of work for no business payoff.

The architecture keeps Fabric for what it does well — data ingestion, feature engineering, and BI dashboards — and adds AWS for what Fabric currently lacks: production-grade model serving with SageMaker, a governed model registry with approval workflows, and infrastructure monitoring with CloudWatch.

This is a pragmatic split, not a theoretical one. The cross-cloud data transfer is under 1 GB of Parquet per month. The cost is negligible and the latency is irrelevant for a monthly batch process.

## 1a. High-Level Architecture Diagram

*See the draw.io diagram: `medallion_architecture.drawio`, Tab 1 (Medallion Architecture).*

```
DATA LAYER (Microsoft Fabric)                    ML SERVING LAYER (AWS af-south-1)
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
│                      ▼          │              │  (versioned, approval-gated)    │
│              Spark Notebook     │              │                                 │
│              (feature eng.)     │              │  CloudWatch + Model Monitor     │
│                      │          │              │  (alarms, PSI drift, alerts)    │
│                      ▼          │              │                                 │
│              Power BI           │              │  [Phase 3] API Gateway +        │
│              (dashboards)       │              │  SageMaker Endpoint (on-demand) │
│                                 │              │                                 │
└─────────────────────────────────┘              └─────────────────────────────────┘
```

**Data flow — six steps, all automated after Phase 1:**

1. The admin system drops a monthly extract. Data Factory validates the schema and lands it in the Lakehouse Bronze layer as raw Parquet.
2. A scheduled Spark notebook cleans and encodes the data using the same logic used during training, packaged as a versioned `.whl` to prevent training-serving skew. Output goes to the Silver layer.
3. Data Factory copies the feature Parquet to an S3 bucket in `af-south-1` via its native S3 connector.
4. SageMaker Batch Transform loads the latest approved model from the Model Registry, scores the full 100k population, and writes predictions back to S3.
5. Data Factory copies scores into the Lakehouse Gold layer as a Delta table.
6. Power BI reads Gold via a SQL Analytics Endpoint. Actuaries and claims managers see risk bands, trends, and member-level probabilities.

**AWS service selection — why each one:**

| Service | Role | Why this service |
|---|---|---|
| **S3** | Feature and score storage | Native Parquet support, versioning for audit, lifecycle policies for cost control, regional residency in `af-south-1` |
| **SageMaker Batch Transform** | Monthly bulk scoring | Pay-per-use compute (no idle cost), handles 100k rows in minutes on `ml.m5.xlarge`, integrates with Model Registry |
| **SageMaker Model Registry** | Governed model lifecycle | Approval gating (`PendingApproval → Approved → Rejected`), artifact versioning, audit trail of who approved what and when |
| **SageMaker Model Monitor** | Data and model quality checks | Scheduled drift detection, integrates with CloudWatch alarms, baseline comparison against training data |
| **CloudWatch** | Operational monitoring | Custom metrics for prediction distributions, alarms for scoring failures and distribution shift, low cost at this scale |
| **API Gateway + SageMaker Endpoint** | On-demand scoring (Phase 3) | REST API for ad-hoc requests (new joiners between monthly runs), throttled, WAF-protected |
| **IAM** | Access control | Least-privilege roles per service, cross-account access patterns for environment separation |
| **KMS** | Encryption | Encryption at rest for S3 and SageMaker artifacts — required for insurance data compliance |

## 1b. Risks, Trade-offs, Cost Implications, and Deployment Recommendations

### Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Cross-cloud data transfer failure | Scoring doesn't run; stale predictions served to business | Retry logic in Data Factory with dead-letter alerting via Teams. CloudWatch alarm if S3 feature file doesn't arrive by expected time. |
| Training-serving skew | Model scores on features computed differently from training, producing silently wrong predictions | Package `data_processing.py` as a versioned `.whl`. Tag it with the same Git SHA as the model artifact. Pipeline refuses to score if versions don't match. |
| Fabric Lakehouse availability | OneLake outage blocks the entire data layer | Monthly scoring cadence provides a natural buffer — a few hours of downtime is tolerable. For tighter SLAs, replicate Silver Parquet to S3 on write. |
| Model artifact corruption or swap | Wrong model scores the population, undetected | Batch Transform logs the model version. CloudWatch alarm compares the logged version against the latest Approved entry in the registry. |
| Regulatory and compliance exposure | Insurance models face actuarial and regulatory scrutiny; an ungoverned model creates audit risk | Model Registry enforces approval gating. Model cards stored alongside artifacts. Fairness checks (false-negative rates by Gender and Province) automated in the evaluation pipeline. |
| Data residency violation | Member health and financial data leaves South Africa | All AWS resources deployed in `af-south-1` (Cape Town). S3 bucket policy denies cross-region replication. VPC endpoints keep traffic off the public internet. |

### Trade-offs

| Decision | What you gain | What you give up | Why this is the right call |
|---|---|---|---|
| Fabric for data + AWS for ML | Data team stays on familiar tooling; AWS brings mature model serving | Cross-cloud data movement adds a failure point | The alternative — full migration to AWS — costs months and disrupts a working team for no model quality improvement |
| Batch Transform over real-time endpoint | ~90% cost reduction; simpler ops | No sub-second scoring for ad-hoc requests | The business consumes scores monthly. Standing up a 24/7 endpoint for monthly consumption wastes money. Add it in Phase 3 if needed. |
| Power BI over QuickSight | No new licences or training; actuaries already use Power BI | Tighter coupling to Microsoft ecosystem | Switching BI tools has zero ML benefit and high change-management cost |
| SageMaker over self-managed containers on ECS | Managed training, serving, registry, monitoring in one platform | Vendor lock-in to SageMaker APIs | The managed overhead reduction is worth it for a small team. Model artifacts are standard (pickle/ONNX) and can migrate if needed. |
| Logistic Regression as production model | Full interpretability, simpler deployment, easier governance approval | Marginally lower predictive power than ensemble approaches | With a 3% positive rate, the signal is largely linear. LR matched XGBoost and DNN on PR-AUC. Actuaries trust coefficients they can inspect. |

### Cost implications

| Component | Monthly cost (100k members) | Notes |
|---|---|---|
| SageMaker Batch Transform | ~$5 | ml.m5.xlarge, runs for minutes once per month |
| S3 storage | <$1 | A few hundred MB of Parquet, versioned |
| Data Factory S3 connector | <$1 | One activity run per month, <1 GB transfer |
| CloudWatch metrics + alarms | ~$3 | Custom metrics, 5 alarms |
| SageMaker Model Monitor | ~$5 | Monthly baseline comparison |
| KMS | <$1 | Key management for encryption at rest |
| **Total infrastructure** | **~$15/month** | |

The infrastructure cost is trivial. The real cost is engineering time — building the pipeline, testing it, getting governance sign-off. The architecture keeps moving parts low to reduce that cost. Fewer services means fewer integration points, fewer permissions to manage, and fewer things to debug at 2 AM.

### Deployment recommendations

**Phase 1 — Months 1–3: Pipeline.**
Stand up the batch pipeline end-to-end. Automate the Fabric notebook, the S3 transfer, the Batch Transform job, and the scores-back-to-Fabric loop. Get one clean monthly run working. This is the foundation — nothing else matters until this works reliably.

**Phase 2 — Months 3–5: Monitoring and governance.**
Add CloudWatch alarms (scoring failure, prediction distribution shift, missing S3 files). Wire up the Model Registry with approval gating. Set up PSI drift checks and Model Monitor baselines. Run the first governed model promotion through the full approval workflow.

**Phase 3 — Months 5–6: CI/CD and optional real-time.**
Add the CI/CD pipeline (GitHub Actions → lint → test → build `.whl` → staging → eval gate → registry → manual approval). Produce the governance documentation package (model card, data lineage, risk assessment). If the business needs on-demand scoring by this point, stand up a SageMaker real-time endpoint behind API Gateway alongside the batch path.

**Why this phasing matters for insurance:**
Insurance regulators and internal audit teams want to see a controlled, documented rollout — not a big-bang deployment. Each phase produces a working, testable system. Phase 1 delivers business value (automated scores). Phase 2 adds the safety nets governance expects. Phase 3 brings engineering maturity. If the timeline compresses, Phase 3 items can defer without blocking production scoring.
