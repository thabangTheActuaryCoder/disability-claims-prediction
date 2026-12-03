# Exercise 1B — Deployment and Governance

## 1. Moving from Development to Governed Production

The prototype is a manually-run Fabric notebook that reads from the Lakehouse and writes CSVs. Getting it to production means solving three problems: reproducibility, auditability, and operational reliability.

**Step 1 — Extract the code from the notebook.** The notebook mixes exploration, data cleaning, training, and evaluation in a single file. Split it into versioned Python modules: `data_processing.py` (cleaning and feature engineering), `train.py` (model training), `evaluate.py` (metrics and diagnostics). Package these as a `.whl` that can be installed in both Fabric notebooks and AWS training containers. This is already done in the current repo.

**Step 2 — Set up environment separation.** Three Fabric workspaces (dev / staging / prod) with matching AWS accounts or at least separate S3 prefixes and SageMaker project namespaces. Code and model artifacts promote through environments only via the CI/CD pipeline — nobody edits the production notebook directly.

**Step 3 — Implement approval gates.** The SageMaker Model Registry holds every trained model with status `PendingApproval`. Promotion to `Approved` requires sign-off from the model owner (data science lead) and an actuarial reviewer. The Batch Transform job only picks up artifacts with `Approved` status. This creates an audit trail: who trained what, when it was approved, and by whom.

**Step 4 — Governance documentation.** Before the first production run, produce a model card (intended use, training data profile, known limitations, fairness assessment, performance metrics) and a data-lineage document (source system → Lakehouse Bronze → Silver → S3 → model → Gold → Power BI). These go to Internal Audit and the governance board alongside the first model approval request.

**Release governance adherence:** Every production change — whether a code update, a model retrain, or a configuration change — flows through a pull request, automated testing, and an approval gate. The pipeline blocks deployment if tests fail or if the model doesn't meet the performance threshold.

## 2. Scoring Architecture: Batch vs Real-Time vs Hybrid

**Recommendation: start with batch, add a real-time endpoint later if needed.**

| Approach | Fits this use case? | Reasoning |
|---|---|---|
| **Batch scoring** | Yes — primary mode | The business consumes scores monthly for portfolio analytics, risk monitoring, and claims management. Scoring 100k members takes a few minutes on a single SageMaker instance. No latency requirement. |
| **Real-time API** | Not initially | There's no current business process that needs sub-second scoring. Standing up a 24/7 endpoint for monthly consumption wastes money and adds operational surface. |
| **Hybrid** | Yes — as the solution matures | Once the batch pipeline is stable, add a lightweight SageMaker real-time endpoint behind API Gateway for ad-hoc requests: scoring new joiners between monthly runs, or integrating with a claims-triage application that needs scores at intake time. |

The hybrid path is the right long-term answer, but building the real-time endpoint in Phase 1 adds complexity without delivering value. The batch pipeline should be rock-solid before anything else gets layered on.

## 3. CI/CD Process

```
GitHub (source of truth)
    │
    ├── Pull Request opened
    │       │
    │       ▼
    │   GitHub Actions
    │   ├── Lint (flake8/ruff)
    │   ├── Unit tests (pytest — data_processing, train, evaluate modules)
    │   ├── Schema contract tests (validate feature matrix shape, dtypes, no nulls)
    │   └── Build .whl artifact
    │       │
    │       ▼
    │   PR review + merge to main
    │       │
    │       ▼
    │   CD pipeline (GitHub Actions or AWS CodePipeline)
    │   ├── Upload .whl to Fabric staging workspace
    │   ├── Run integration test: feature pipeline on a 1k-row sample
    │   ├── Trigger SageMaker Training Job on staging data
    │   ├── Evaluation gate: PR-AUC ≥ champion − tolerance?
    │   │       │
    │   │  Pass ─┼── Fail → block, notify team via SNS + Teams
    │   │       │
    │   │       ▼
    │   ├── Register model in SageMaker Model Registry (PendingApproval)
    │   └── Notify model owner for manual approval
    │           │
    │           ▼
    │       Approval → promote .whl to prod workspace,
    │       model status → Approved
    │       Batch Transform picks up new version on next run
    │
    └── (Rollback: reject model in registry, revert .whl)
```

**What the CI/CD includes:**

- **Linting and formatting** — catches style issues before review.
- **Unit tests** — verify that `data_processing.py` handles edge cases (Salary format variants, Age outliers, missing values, unseen Scheme_Code values). Verify that `train.py` runs on a small sample without errors. Verify that `evaluate.py` metrics functions return valid numbers.
- **Schema contract tests** — the feature matrix must have the expected number of columns, the expected dtypes, and zero nulls after processing. This catches silent changes in the upstream data or in the cleaning code.
- **Integration test** — run the full pipeline (load → clean → train → score) on a small sample in the staging environment. Verifies that Fabric and AWS components work together.
- **Evaluation gate** — the retrained model must meet a minimum PR-AUC threshold (pegged to the current champion's PR-AUC minus a small tolerance, e.g., 0.005). This prevents regressions from reaching production.
- **Manual approval** — a human reviews the model card, checks the fairness metrics, and approves promotion. This step is non-negotiable in an insurance environment.

## 4. MLOps and Governance

### Experiment tracking

Use Fabric's built-in MLflow integration. Every training run logs:
- Hyperparameters (learning rate, max depth, ensemble size, oversampling ratio)
- Evaluation metrics per fold (ROC-AUC, PR-AUC, Brier score, calibration error)
- Feature importance rankings
- Training data version (hash of the input Parquet)
- Feature pipeline version (Git SHA of the `.whl`)
- Random seed

Fabric's MLflow server is already available in the workspace — no separate infrastructure to manage. If training moves to SageMaker, the SageMaker job can still log to the same MLflow tracking URI.

### Model registry

SageMaker Model Registry. Each entry stores:
- Model artifact (serialised model file in S3)
- Metadata: training data hash, hyperparameters, evaluation metrics, feature pipeline version
- Status: `PendingApproval` / `Approved` / `Rejected` / `Archived`
- Approval history: who approved, when, with what justification

The registry is the single source of truth for which model is in production.

### Testing

Three layers:
- **Unit tests**: individual functions in `data_processing.py`, `train.py`, `evaluate.py`. Run on every PR.
- **Schema/contract tests**: validate the feature matrix shape, dtypes, null counts. Run on every pipeline execution.
- **Integration tests**: end-to-end pipeline on sample data in the staging environment. Run on deployment.

### Data validation

Built into the Fabric Spark notebook that runs feature engineering:
- Row count within expected range (flag if population changes by more than 10%)
- Null rates per column within historical bounds
- No new unseen values in categorical columns (or flag them for review)
- PSI per feature against the training distribution
- Salary, Age, and other continuous features within expected ranges

If any check fails, the notebook writes an error to a monitoring table, sends a Teams alert, and optionally blocks the S3 export (depending on severity).

### Monitoring

Split across platforms:

**Fabric side:**
- Data quality metrics (null rates, PSI, row counts) in a monitoring Delta table, surfaced in a Power BI data-quality dashboard.
- Pipeline execution status (Data Factory pipeline success/failure).

**AWS side:**
- Prediction distribution: mean, standard deviation, percentiles of predicted probabilities per monthly batch. CloudWatch custom metrics.
- Alarms: scoring job failure, prediction distribution shift beyond threshold, S3 file not received on schedule, model version mismatch.
- SageMaker Model Monitor: scheduled data-quality and model-quality checks.

### Model drift

Two types to track:

**Data drift (detectable immediately):**
Compute PSI per feature each month, comparing the current scoring input against the training data distribution. Thresholds: PSI < 0.1 (no action), 0.1–0.25 (investigate), ≥ 0.25 (consider retraining). This runs in the Fabric notebook and alerts via Teams.

**Concept drift (detectable after outcome window):**
Once actual claim outcomes arrive (12 months after scoring), compare predicted probabilities against observed claim rates across risk bands. Degradation in Brier score or PR-AUC on live data confirms the feature-target relationship has shifted. This feedback loop is slow, so the data drift signals serve as early warning.

### Retraining

Quarterly scheduled retraining using the latest 24 months of labelled data. The retrained model must pass the evaluation gate (PR-AUC ≥ champion − tolerance) before it can replace the current production model.

Why not retrain monthly? With a 12-month outcome window, each month adds limited new labelled data. Monthly retraining introduces instability without proportionate benefit.

Emergency retraining triggers: PSI ≥ 0.25 on multiple features, or concept drift detected when outcomes arrive.

### Rollback procedures

1. Set the current model status to `Rejected` in the SageMaker Model Registry.
2. Batch Transform automatically falls back to the previous `Approved` version.
3. If the feature pipeline also changed, revert the Fabric `.whl` to the version matching the previous model's Git SHA.
4. Re-score the current month with the rolled-back model and pipeline.
5. Post-mortem: review what the evaluation gate missed.

Rollback is fast because previous artifacts remain in S3, the Model Registry, and Fabric Lakehouse files. No retraining is needed for an immediate rollback.

## 5. Evidence for Internal Governance Approval and Audit Reviews

**For governance approval (before first production deployment):**

- **Model card**: intended use case, target population, training data characteristics, algorithm description, known limitations, performance metrics (ROC-AUC, PR-AUC, calibration), fairness assessment (false-negative rates by Gender, Province).
- **Data lineage document**: end-to-end flow from source system through Lakehouse Bronze/Silver to model input, model output, Gold layer, and Power BI. Names the owner of each step.
- **Validation report**: hold-out test results, cross-validation results, comparison to baseline (a "predict the base rate" model), stability of predictions across random seeds.
- **Feature engineering specification**: what each feature is, how it's computed, how missing values are handled, what encoding is used. Maps back to the source columns.
- **Risk assessment**: what happens if the model fails silently (wrong predictions served with no alert)? What's the worst-case business impact? What controls are in place (monitoring, alarms, rollback)?

**For audit reviews (ongoing):**

- **Model Registry audit trail**: every model version with its training data hash, hyperparameters, metrics, approval status, approver, and timestamp.
- **Prediction logs**: every monthly scoring output stored in the Gold layer with model version and score date. Auditors can reproduce any historical prediction.
- **Drift monitoring history**: monthly PSI values and prediction distribution statistics. Shows whether the model's operating environment has changed.
- **Change log**: Git history for all code changes, linked to the model versions they produced. Auditors can trace any prediction back to the exact code and data that produced it.
- **Retraining records**: when each retrain happened, what data it used, how performance compared to the champion, who approved the promotion.
- **Incident reports**: any post-mortems from prediction quality degradation, with root cause and resolution.
