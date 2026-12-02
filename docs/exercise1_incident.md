# Exercise 1C — Production Incident: Prediction Quality Degradation

## Scenario

The monthly claims prediction model has been in production for six months. The latest scoring run completed without pipeline errors, but the business team reports that the model's risk-band distribution has shifted noticeably: far fewer members are being flagged as high-risk compared to previous months.

## Investigation Framework

### 1. Confirm the symptom

Before diagnosing, quantify the problem:

- Pull the prediction distribution from the current and previous three months.
- Compare the fraction of members in each risk band (low / medium / high / very high).
- Compute the PSI between the current month's predicted probabilities and the training distribution.

If the shift is real (not a reporting bug), proceed.

### 2. Data quality checks (most likely root cause)

Data issues cause the majority of model degradation in practice. Check in order of likelihood:

| Check | What to look for |
|---|---|
| **Schema validation** | Did the upstream CSV schema change? New columns, renamed columns, different delimiters. |
| **Missing-value rates** | Did the proportion of nulls in Service_Years, Salary, or Hospital_Admissions spike? A change in the admin system's export logic could send blanks where there used to be values. |
| **Salary formatting** | Did the Salary column format change (e.g., from "548 599" to "548599" or "R548,599")? The cleaning function expects space-separated thousands; a format change would produce incorrect numeric values or NaNs. |
| **Categorical distribution shift** | Did a new Scheme_Code or Industry value appear that wasn't in the training data? Frequency encoding would assign it a near-zero frequency, dampening its signal. |
| **Outlier injection** | Did the Age=999 problem recur, or did a new data-entry error appear (e.g., Salary=0 for a large group)? |
| **Population change** | Did the insured population change materially? A large employer leaving or joining the scheme shifts the demographic profile. |

Run these checks as SQL queries against the raw landing data and the processed feature table. Most can be automated as data-quality tests (e.g., Great Expectations or dbt tests) to catch problems before scoring.

### 3. Feature-level diagnosis

If the input data looks clean, dig into the features:

- Compare feature distributions between the current month and the training data, feature by feature. Use Kolmogorov–Smirnov tests or simple histogram overlays.
- Identify which features shifted the most. If Occupation_Class distribution changed (e.g., fewer Class_4_High_Risk members), the model is correctly scoring a lower-risk population, and the shift is real rather than a model failure.

### 4. Model-level checks

If features haven't shifted materially:

- Re-score a small hold-out from the training data with the production model to verify that the model artifact itself hasn't been corrupted or swapped.
- Check whether the model version in production matches the latest approved version in the Model Registry.
- Review the feature-engineering code for recent changes (even "harmless" refactors can introduce bugs — e.g., a one-hot column being dropped).

### 5. Upstream system changes

Contact the administration-system team:

- Did they release a new version of their export?
- Did they change how any field is calculated or populated?
- Did they backfill historical data, changing the semantics of fields like Hospital_Admissions_Last3Y?

## Resolution Decision Tree

```
Symptom: Risk-band distribution shifted
│
├── Data schema or format changed?
│   └── Fix the ingestion/cleaning pipeline → re-score → verify
│
├── Missing-value rates spiked?
│   └── Fix upstream or adjust imputation → re-score → verify
│
├── New categorical values appeared?
│   └── Retrain with updated data or add fallback encoding → re-score
│
├── Population genuinely changed?
│   └── The model is behaving correctly. Communicate to business
│       that the shift reflects real demographic change, not model failure.
│       Consider retraining on the updated population.
│
├── Model artifact corrupted or wrong version deployed?
│   └── Rollback to previous approved version → re-score → investigate
│       how the wrong artifact was deployed
│
└── None of the above?
    └── Trigger an emergency retrain on the latest labelled data.
        Run the evaluation gate. If the new model passes, deploy it.
        If it doesn't, escalate — the underlying data-generating process
        may have shifted enough that the model needs a structural change
        (new features, different algorithm).
```

## Prevention Measures

After resolving the incident, add:

1. **Automated data-quality gates** in the ingestion pipeline that block scoring when schema, null rates, or distribution PSI exceed thresholds.
2. **Prediction-distribution monitoring** as a CloudWatch alarm — alert when the current month's mean predicted probability differs from the trailing 3-month average by more than 2 standard deviations.
3. **A/B logging** that captures both the production model's scores and a shadow model's scores, allowing quick comparison when anomalies surface.
4. **Runbook** documenting this investigation framework so that the next on-call engineer can follow the same steps without starting from scratch.
