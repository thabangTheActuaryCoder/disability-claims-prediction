# Exercise 1C — Production Incident: Prediction Quality Degradation

## Scenario

The monthly claims prediction model has been in production for six months. The latest scoring run completed without pipeline errors, but the business team reports that the model's risk-band distribution has shifted noticeably: far fewer members are being flagged as high-risk compared to previous months.

## Investigation Framework

### 1. Confirm the symptom

Before diagnosing, quantify the problem. The monitoring data lives in two places:

**Fabric (Gold layer — prediction history table):**
- Pull the prediction distribution from the current and previous three months.
- Compare the fraction of members in each risk band (low / medium / high / very high).
- Check the Power BI dashboard trend chart — if the shift is visible there, the business team's report is likely accurate.

**AWS (CloudWatch):**
- Check whether the CloudWatch prediction-distribution alarm fired. If it didn't, the alarm thresholds may be too loose.
- Pull the PSI metric from the latest run. PSI > 0.25 between the current month's scores and the trailing three-month average confirms a meaningful distributional shift.

If the shift is real (not a reporting bug or a Power BI filter issue), proceed.

### 2. Data quality checks (most likely root cause)

Data issues cause the majority of model degradation in practice. The Fabric Spark notebook that runs feature engineering already computes null rates and row counts — check that monitoring Delta table first.

| Check | What to look for | Where to look |
|---|---|---|
| **Schema validation** | Did the upstream CSV schema change? New columns, renamed columns, different delimiters. | Fabric Data Factory pipeline logs; Bronze layer raw file inspection. |
| **Missing-value rates** | Did nulls in Service_Years, Salary, or Hospital_Admissions spike? A change in the admin system's export logic could send blanks where there used to be values. | Monitoring Delta table in Fabric (null-rate columns). |
| **Salary formatting** | Did the Salary column format change (e.g., from "548 599" to "548599" or "R548,599")? The cleaning function expects space-separated thousands; a format change would produce incorrect numeric values or NaNs. | Spot-check a sample of raw rows in Bronze vs. cleaned rows in Silver. |
| **Categorical distribution shift** | Did a new Scheme_Code or Industry value appear that wasn't in the training data? Frequency encoding would assign it a near-zero frequency, dampening its signal. | Compare distinct values in the current month's Silver table against the training data's value set (stored as a reference table in the Lakehouse). |
| **Outlier injection** | Did the Age=999 problem recur, or did a new data-entry error appear (e.g., Salary=0 for a large group)? | Distribution stats in the monitoring table; histogram overlays in the Fabric notebook. |
| **Population change** | Did the insured population change materially? A large employer leaving or joining the scheme shifts the demographic profile. | Row count trend; Employer_Size and Scheme_Code frequency shifts. |

Most of these checks can be automated as assertions in the Fabric Spark notebook. When an assertion fails, the notebook should write to the monitoring table and optionally block the scoring run.

### 3. Feature-level diagnosis

If the input data looks clean, dig into the features:

- Compare feature distributions between the current month and the training data, feature by feature. Use Kolmogorov-Smirnov tests or histogram overlays. The Fabric notebook can compute per-feature PSI and write it to the monitoring table.
- Identify which features shifted the most. If Occupation_Class distribution changed (e.g., fewer Class_4_High_Risk members), the model is correctly scoring a lower-risk population, and the shift is real rather than a model failure.

### 4. Model-level checks

If features haven't shifted materially:

- **Re-score a hold-out.** Take a small hold-out sample from the training data (stored in the Lakehouse Gold layer for reproducibility), score it with the production model on SageMaker, and compare against the expected predictions. If the scores differ, the model artifact may be corrupted or swapped.
- **Verify model version.** Check the SageMaker Model Registry — does the model version used in the latest Batch Transform match the latest "Approved" version? Cross-reference the Git SHA tag.
- **Review feature pipeline changes.** Check whether the `.whl` version in the Fabric environment matches the one the model was trained against. Even a "harmless" refactor in `data_processing.py` can introduce subtle bugs — a one-hot column being dropped, an imputation value changing, or an encoding mapping drifting.

### 5. Upstream system changes

Contact the administration-system team:

- Did they release a new version of their export?
- Did they change how any field is calculated or populated?
- Did they backfill historical data, changing the semantics of fields like Hospital_Admissions_Last3Y?

This step often reveals the root cause when the data "looks clean" at a glance but the upstream definitions have silently changed.

## Resolution Decision Tree

```
Symptom: Risk-band distribution shifted
│
├── Data schema or format changed?
│   └── Fix the ingestion/cleaning pipeline in Fabric
│       → re-run the Spark notebook → re-score on SageMaker → verify
│
├── Missing-value rates spiked?
│   └── Fix upstream source or adjust imputation logic
│       → re-run Fabric pipeline → re-score → verify
│
├── New categorical values appeared?
│   └── Retrain model with updated data, or add fallback encoding
│       for unseen categories → re-score
│
├── Population genuinely changed?
│   └── The model is behaving correctly. Communicate to business
│       that the shift reflects real demographic change, not model
│       failure. Consider retraining on the updated population.
│
├── Feature pipeline version mismatch?
│   └── Roll back the Fabric .whl to the version matching the
│       production model's Git SHA → re-run features → re-score
│
├── Model artifact corrupted or wrong version deployed?
│   └── Rollback to previous approved version in SageMaker Model
│       Registry → re-score → investigate how the wrong artifact
│       was deployed
│
└── None of the above?
    └── Trigger an emergency retrain on the latest labelled data.
        Run the evaluation gate. If the new model passes, deploy it.
        If it doesn't, escalate — the underlying data-generating
        process may have shifted enough that the model needs a
        structural change (new features, different algorithm).
```

## Prevention Measures

After resolving the incident, add:

1. **Automated data-quality gates** in the Fabric Spark notebook that block the S3 export (and therefore scoring) when schema, null rates, or distribution PSI exceed thresholds. The notebook should fail loudly rather than pass silently.
2. **Prediction-distribution monitoring** as a CloudWatch alarm — alert when the current month's mean predicted probability differs from the trailing 3-month average by more than 2 standard deviations. Mirror this as a row in the Fabric monitoring table so it appears on the Power BI data-quality dashboard.
3. **Version-lock enforcement** in the CI/CD pipeline. The Batch Transform job should refuse to run if the feature `.whl` version in Fabric doesn't match the model's training metadata. This catches pipeline-model mismatches before they produce incorrect scores.
4. **Shadow scoring.** Run a challenger model alongside the production model. Store both sets of scores in the Gold layer. When the production model's distribution shifts, compare it to the challenger's — if both shift in the same direction, the cause is likely data-driven; if only one shifts, the cause is model-specific.
5. **Runbook** documenting this investigation framework so the next on-call engineer can follow the same steps without starting from scratch. Store the runbook in the team's wiki and link it from the CloudWatch alarm description and the Teams alert.
