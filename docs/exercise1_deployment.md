# Exercise 1B — Deployment, Governance, and MLOps

## CI/CD Pipeline

```
Developer push
      │
      ▼
GitHub Actions (lint, unit tests, data-schema tests)
      │
      ▼
CodePipeline / GitHub Actions CD
      │
      ├── Build feature-engineering container (or package Lambda zip)
      ├── Build model training container
      └── Run integration tests against sample data
              │
              ▼
        SageMaker Training Job (retrain on latest data)
              │
              ▼
        Evaluation gate: PR-AUC ≥ threshold?
              │
         Yes ──┼── No → block deployment, notify team
              │
              ▼
        Register model artifact in SageMaker Model Registry
        (status: PendingApproval)
              │
              ▼
        Manual approval by model owner / governance board
              │
              ▼
        Promote to "Approved" → Batch Transform picks up new version
```

### Key principles

- **Immutable artifacts.** Every model is a versioned artifact in the Model Registry with metadata: training data hash, hyperparameters, evaluation metrics, approval status.
- **No manual deployments.** All environment changes flow through the pipeline. No SSH into production to swap a pickle file.
- **Gated promotion.** A model moves from development → staging → production only after passing automated metric thresholds and a human review.

## Experiment Tracking

Use MLflow (self-hosted on EC2 or Fargate) or SageMaker Experiments to log:

- Hyperparameters (learning rate, max_depth, pos_weight, etc.)
- Evaluation metrics per fold (ROC-AUC, PR-AUC, calibration error)
- Feature importance rankings
- Training data version (hash of the input Parquet)
- Random seed

This lets any team member reproduce a past experiment and compare it against the current champion model.

## Model Monitoring and Drift Detection

### Data drift

Compare the feature distributions of each month's scoring input against the training data distribution. The Population Stability Index (PSI) is a standard metric for this in insurance:

- PSI < 0.1 → no significant shift
- 0.1 ≤ PSI < 0.25 → moderate shift, investigate
- PSI ≥ 0.25 → significant shift, consider retraining

Compute PSI per feature and overall. Store results in CloudWatch custom metrics and alert when any feature crosses the 0.25 threshold.

### Concept drift

Once actual claim outcomes become available (12 months after scoring), compare predicted probabilities against observed claim rates across risk bands. Degradation in the Brier score or PR-AUC on live data signals that the relationship between features and the target has shifted.

This feedback loop is slow (12-month outcome window), so early indicators matter: upstream data quality changes, sudden shifts in Scheme_Code distribution, or new industry codes appearing in the data.

### Automated retraining

Schedule quarterly retraining jobs that incorporate the latest 24 months of labelled data. The retrained model must pass the evaluation gate (PR-AUC ≥ champion's PR-AUC minus a tolerance) before it can replace the current production model.

Avoid retraining on every monthly batch: with a 12-month outcome window, each month adds limited new signal, and frequent retraining introduces instability.

## Governance

### Model risk management

This model influences underwriting decisions and member-level risk assessments. Governance requirements include:

- **Model card**: A document (stored alongside the model artifact) recording the intended use case, training data characteristics, known limitations, fairness assessment, and performance metrics.
- **Approval workflow**: New model versions require sign-off from the model owner (data science lead) and a member of the actuarial or risk team before production deployment.
- **Audit trail**: The Model Registry retains every version, its metrics, who approved it, and when. No model is deleted, only archived.
- **Fairness review**: Before approving a new version, check that the model's false-negative rate does not vary disproportionately across Gender or Province groups. This is particularly important in insurance, where regulatory bodies scrutinize underwriting models for unfair discrimination.

### Access control

- **Training data**: Restricted to the data science team. The S3 bucket uses bucket policies and IAM roles, not shared credentials.
- **Model artifacts**: Read access for the scoring pipeline's execution role; write access only for the training pipeline.
- **Prediction API**: API keys scoped to authorised internal applications. No public access.
- **PII handling**: Member_ID is a pseudonymised identifier. Salary and demographic features are sensitive — the prediction API returns only risk scores, not raw features.

## Rollback Strategy

If a newly deployed model performs poorly in production:

1. The on-call engineer sets the model status to "Rejected" in the Model Registry.
2. The Batch Transform job automatically falls back to the previous "Approved" version.
3. A post-mortem reviews what the evaluation gate missed (e.g., data drift between the training window and the scoring period).

Rollback is fast because the previous model artifact is still in S3 and registered in the Model Registry. No retraining is needed.
