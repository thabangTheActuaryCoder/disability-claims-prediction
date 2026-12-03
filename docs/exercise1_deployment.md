# Exercise 1B — Deployment, Governance, and MLOps

## CI/CD Pipeline

The pipeline spans both platforms. Code lives in GitHub. Data and feature work runs in Fabric. Model training, registration, and serving run in AWS.

```
Developer push (GitHub)
      │
      ▼
GitHub Actions
  ├── Lint + unit tests (src/ modules)
  ├── Data-schema contract tests
  └── Package data_processing.py as .whl
      │
      ▼
Fabric Deployment (feature pipeline)
  ├── Upload .whl to Fabric Lakehouse files
  ├── Update Spark notebook environment
  └── Run integration test on a sample CSV
      │
      ▼
AWS Deployment (model pipeline)
  ├── SageMaker Training Job (retrain on latest labelled data)
  │       │
  │       ▼
  ├── Evaluation gate: PR-AUC ≥ threshold?
  │       │
  │  Yes ─┼── No → block deployment, notify team via SNS + Teams
  │       │
  │       ▼
  ├── Register model artifact in SageMaker Model Registry
  │   (status: PendingApproval)
  │       │
  │       ▼
  └── Manual approval by model owner / governance board
          │
          ▼
    Promote to "Approved" → Batch Transform picks up new version
```

### Key principles

- **Immutable artifacts.** Every model is a versioned artifact in the SageMaker Model Registry with metadata: training data hash, hyperparameters, evaluation metrics, approval status. The feature-engineering `.whl` is similarly versioned in Fabric.
- **No manual deployments.** All environment changes flow through the pipeline. Nobody SSHs into a production VM to swap a pickle file, and nobody manually edits a Fabric notebook in production.
- **Gated promotion.** A model moves from development to staging to production only after passing automated metric thresholds and a human review.
- **Synchronised versioning.** The model artifact and the feature-engineering package carry matching version tags. A model trained against `data_processing v2.1` must be scored with `data_processing v2.1`. The pipeline enforces this by tagging both artifacts with the same Git SHA.

## Experiment Tracking

Use MLflow — either self-hosted on EC2/Fargate or through Fabric's built-in MLflow integration (Fabric provides a managed MLflow tracking server per workspace).

Log for every training run:
- Hyperparameters (learning rate, max_depth, scale_pos_weight, ensemble size, etc.)
- Evaluation metrics per fold (ROC-AUC, PR-AUC, calibration error)
- Feature importance rankings
- Training data version (hash of the input Parquet)
- Random seed
- The feature-engineering package version used to produce the training features

Fabric's MLflow integration is convenient because the data science team already works in Fabric notebooks. If the model training itself moves to SageMaker, the SageMaker training job can log to the same MLflow server via the tracking URI.

## Model Monitoring and Drift Detection

### Data drift

Compare the feature distributions of each month's scoring input against the training data distribution. The Population Stability Index (PSI) is standard in insurance for this:

- PSI < 0.1 — no significant shift
- 0.1 ≤ PSI < 0.25 — moderate shift, investigate
- PSI ≥ 0.25 — significant shift, consider retraining

Compute PSI per feature and overall. The Fabric Spark notebook already touches the data, so PSI computation fits naturally at the end of the feature-engineering step. Write results to a monitoring Delta table that Power BI reads.

On the AWS side, SageMaker Model Monitor can run a scheduled data-quality check on the feature input as a second line of defence.

### Concept drift

Once actual claim outcomes become available (12 months after scoring), compare predicted probabilities against observed claim rates across risk bands. Degradation in the Brier score or PR-AUC on live data signals that the relationship between features and the target has shifted.

This feedback loop is slow — 12-month outcome window — so early indicators matter: upstream data-quality changes, sudden shifts in Scheme_Code distribution, or new industry codes appearing in the data.

The Fabric Lakehouse is a natural place to store both predictions and eventual outcomes in the same Gold layer, making back-testing straightforward with a SQL join.

### Automated retraining

Schedule quarterly retraining jobs that incorporate the latest 24 months of labelled data. The retrained model must pass the evaluation gate (PR-AUC ≥ champion's PR-AUC minus a tolerance) before it can replace the current production model.

Avoid retraining on every monthly batch: with a 12-month outcome window, each month adds limited new signal, and frequent retraining introduces instability.

The retraining trigger can be a Fabric Data Factory pipeline that runs on a cron schedule, calls the AWS training job via an HTTP activity (SageMaker API), and waits for completion before proceeding to the evaluation gate.

## Governance

### Model risk management

This model influences underwriting decisions and member-level risk assessments. Governance requirements:

- **Model card**: A document stored alongside the model artifact in the SageMaker Model Registry. Records the intended use case, training data characteristics, known limitations, fairness assessment, and performance metrics. A copy lives in the Fabric Lakehouse as a versioned markdown or PDF so that actuarial reviewers can access it without AWS console access.
- **Approval workflow**: New model versions require sign-off from the model owner (data science lead) and a member of the actuarial or risk team. The SageMaker Model Registry enforces `PendingApproval` status. Approval can be routed through an internal ticketing system or a Teams-based notification with approve/reject buttons (via Power Automate).
- **Audit trail**: The Model Registry retains every version, its metrics, who approved it, and when. No model is deleted, only archived. Fabric's OneLake retains historical feature snapshots and prediction outputs in Delta format, providing a complete lineage from raw data through features to scores.
- **Fairness review**: Before approving a new version, check that the model's false-negative rate does not vary disproportionately across Gender or Province groups. Run this as an automated step in the evaluation gate. This matters in insurance — regulatory bodies scrutinise underwriting models for unfair discrimination.

### Access control

| Resource | Who | How |
|---|---|---|
| Raw data (Bronze layer) | Data engineering team | Fabric workspace roles (Admin, Member, Contributor) |
| Feature tables (Silver layer) | Data science team + feature pipeline service account | Fabric workspace roles + OneLake permissions |
| Prediction output (Gold layer) | Actuarial team, underwriters, dashboard users | SQL Analytics Endpoint with row-level security in Power BI |
| Model artifacts (S3 + Model Registry) | Training pipeline execution role (write), scoring pipeline role (read) | IAM roles, no shared credentials |
| Prediction API (if stood up) | Authorised internal applications | API keys scoped per consumer, no public access |
| PII handling | — | Member_ID is pseudonymised. Salary and demographic features are sensitive. The Power BI dashboard and API return risk scores, not raw features. |

## Rollback Strategy

If a newly deployed model performs poorly in production:

1. The on-call engineer sets the model status to "Rejected" in the SageMaker Model Registry.
2. The Batch Transform job automatically falls back to the previous "Approved" version.
3. If the feature-engineering package also changed, revert the Fabric notebook environment to the previous `.whl` version (tagged with the matching Git SHA).
4. Re-score the current month's data with the rolled-back model and feature pipeline.
5. A post-mortem reviews what the evaluation gate missed — typically data drift between the training window and the scoring period, or a subtle bug in the feature pipeline that passed unit tests but produced different distributions at scale.

Rollback is fast because previous model artifacts remain in S3 and the Model Registry, and previous feature package versions remain in the Fabric Lakehouse files. No retraining is needed for an immediate rollback.
