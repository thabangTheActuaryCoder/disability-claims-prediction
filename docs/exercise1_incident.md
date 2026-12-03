# Exercise 1C — Production Incident Scenario

## Scenario

Six months after deployment:
- Prediction quality deteriorates
- Claim incidence changes significantly
- Business users challenge model outputs
- No technical failures are detected

## 6a. Investigation Approach

The pipeline ran without errors, so the problem isn't a crash — it's a silent degradation. This is harder to diagnose because the system looks healthy from an infrastructure perspective. The investigation works from the outside in: start with what the business sees, then trace backward through predictions, features, and source data.

**Step 1 — Quantify the symptom.**

Pull the prediction distributions from the Lakehouse Gold layer for the current month and the previous five months. Compare:
- Mean predicted probability per month
- Fraction of members in each risk band (low / medium / high / very high)
- PSI between current and previous months

Also pull the actual claim incidence data for the months where outcomes are now available (the first scored months, since it's been six months). Compare predicted claim rates to observed claim rates by risk band.

This tells you two things: (a) whether the model's output distribution has shifted, and (b) whether the model's predictions were accurate when they were made but the underlying claim rate has since changed.

**Step 2 — Check the data.**

Data problems cause the majority of silent model degradation. Check in this order:

| Check | What you're looking for | Where |
|---|---|---|
| Schema changes | Did the upstream CSV add, rename, or reorder columns? | Fabric Data Factory logs, Bronze layer |
| Missing-value spike | Did nulls in Service_Years, Salary, or Hospital_Admissions jump? | Monitoring Delta table |
| Salary formatting | Did the format change (e.g., "548 599" → "548599" or "R548,599")? | Spot-check Bronze vs Silver rows |
| New categorical values | Did a Scheme_Code or Industry value appear that wasn't in training? Frequency encoding assigns near-zero frequency to unseen values. | Compare current Silver distinct values to the training reference table |
| Outlier recurrence | Did Age=999 or Salary=0 reappear? | Distribution stats in monitoring table |
| Population composition | Did a large employer join or leave the scheme? | Row count trend, Employer_Size and Scheme_Code frequency shifts |

**Step 3 — Check the features.**

If the raw data looks clean, compare feature distributions against the training data, feature by feature. Compute per-feature PSI or run Kolmogorov-Smirnov tests. Identify which features shifted most. If Occupation_Class distribution changed (e.g., fewer high-risk members because a construction employer left the scheme), the model may be correctly scoring a different population — the problem is demographic shift, not model failure.

**Step 4 — Check the model.**

If features haven't shifted:
- Re-score a hold-out sample from the training data with the production model. If the scores differ from what they were at training time, the artifact may be corrupted or swapped.
- Verify the model version in the SageMaker Model Registry matches what Batch Transform actually used.
- Check whether the feature pipeline `.whl` version in Fabric matches the version the model was trained against. Even a minor code change in `data_processing.py` can silently alter feature values.

**Step 5 — Check upstream.**

Contact the admin system team. Ask directly:
- Did you change the export format or logic?
- Did you backfill or recalculate any fields?
- Did Hospital_Admissions_Last3Y get redefined to cover a different time window?

This step often reveals the root cause when everything else looks clean.

## 6b. Root Cause Analysis

The most likely root causes, ranked by frequency in production ML systems:

**1. Upstream data change (most common).** The admin system team changed how a field is populated — perhaps Hospital_Admissions_Last3Y now counts outpatient visits, or Salary switched from annual to monthly — without notifying the analytics team. The feature pipeline processes the values as before, but they now mean something different. The model receives inputs that fall outside its training distribution, and predictions degrade.

**2. Population drift.** A large employer left or joined the scheme, shifting the demographic profile. The model was trained on a different population mix and hasn't been retrained. This isn't a model bug — it's a distributional shift in the real world. The correct response is retraining, not debugging.

**3. Concept drift.** The relationship between risk factors and claim incidence has genuinely changed. Perhaps economic conditions shifted (more claims during recessions), or a policy change altered claim behaviour. The model's coefficients are correct for the training period but no longer reflect the current reality. This is detectable once outcomes arrive — predicted probabilities diverge from observed claim rates within each risk band.

**4. Feature pipeline version mismatch.** A code change to `data_processing.py` was deployed to Fabric without retraining the model. The model receives features computed with slightly different logic (a changed imputation value, a dropped one-hot column, a different encoding mapping). The version-lock check in the pipeline should catch this, but if it wasn't implemented or was bypassed, it's a plausible root cause.

**5. Model artifact issue.** The wrong model version was promoted, or an artifact was corrupted during S3 transfer. The Model Registry audit trail and a re-score of held-out training data can confirm or rule this out.

**How to confirm the root cause:** Each hypothesis has a specific test. Run them in order. The first one that shows a discrepancy is usually the cause — multiple simultaneous root causes are rare.

## 6c. Resolution Strategy

**Immediate response (within 24 hours):**

- If the root cause is a data or pipeline issue: fix the ingestion or cleaning logic, re-run the Fabric notebook, re-score on SageMaker, and push corrected predictions to the Gold layer. Notify business users that the previous month's scores were affected and provide the corrected version.
- If the root cause is a model artifact or version mismatch: roll back to the previous approved model in the Model Registry, revert the Fabric `.whl` to the matching version, re-score, and investigate how the mismatch occurred.
- If the root cause is population or concept drift: the current scores may be the best the model can do given the shifted reality. Communicate this to the business — the model isn't broken, the world changed. Then trigger an emergency retrain.

**Short-term fix (within 1–2 weeks):**

- If retraining is needed: retrain on the most recent 24 months of labelled data (or whatever's available given the 12-month outcome window). Run through the full evaluation gate: PR-AUC comparison against the champion, fairness checks, calibration assessment. If the new model passes, promote it through the normal approval workflow.
- If new categorical values caused the issue: add fallback encoding for unseen values (e.g., map to the median frequency) and retrain.

**Long-term prevention:**

- **Automated data-quality gates** in the Fabric notebook that block the S3 export when schema, null rates, or distribution PSI exceed thresholds. The notebook should fail loudly rather than produce silently wrong features.
- **Version-lock enforcement** in the scoring pipeline. The Batch Transform job refuses to run if the feature `.whl` version doesn't match the model's training metadata.
- **Prediction-distribution monitoring** as a CloudWatch alarm. Alert when the current month's mean predicted probability differs from the trailing 3-month average by more than 2 standard deviations.
- **Shadow scoring.** Run a challenger model alongside the champion. Store both sets of scores in the Gold layer. When the champion's distribution shifts, compare it to the challenger's: if both shift the same way, the cause is data-driven; if only one shifts, the cause is model-specific.
- **Runbook.** Document this investigation framework so the next on-call engineer can follow the same steps. Store it in the team wiki and link it from the CloudWatch alarm and the Teams alert channel.
- **Stakeholder communication protocol.** When business users challenge model outputs, the first response should be "we're investigating" with a timeline, not a defence of the model. Trust erodes fast when model owners appear dismissive of business feedback.
