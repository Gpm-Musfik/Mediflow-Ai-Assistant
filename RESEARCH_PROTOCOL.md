# Research protocol and thesis outline
## Research question
Compare three fixed machine learning algorithms and a prevalence baseline for predicting recorded readmission within 30 days of discharge for historical diabetes encounters. Investigate discrimination, calibration, threshold-dependent performance, uncertainty and subgroup variability. Integrate results in a fictional case-management interface. Do not claim clinical benefit.

## Data and eligibility
UCI Diabetes 130-US Hospitals (1999–2008), 101,766 encounters in original data. Binary target `<30` vs `>30` or `NO`. An encounter is the prediction unit; patient is the grouping unit. Exclude missing IDs, duplicate encounter IDs, invalid outcomes, missing discharge disposition and codes 11,13,14,19,20,21 (death/hospice; confirm against supplied mapping before real-data analysis). Record sequential cohort counts. Seven numeric predictors available at discharge: hospital stay, lab procedures, procedures, medications, prior outpatient, emergency and inpatient visits. Age and gender are audit-only. IDs and discharge outcome are not predictors. Historical dataset lacks dependable external hospital readmission ascertainment and does not establish contemporary clinical performance. Missingness is reported; median imputation and scaling fitted on training only. Review clinically implausible values and complete data quality audit before final analysis.

## Experimental plan
- Fixed seed 42 with subsequent independent seeds for grouped splits; approximately 50/10/10/10/20% patient groups (train, selection, calibration, threshold, test). Actual encounter counts may differ. Assert no patient overlap and both classes present in each partition.
- Dummy prevalence, logistic regression, random forest, histogram gradient boosting. Fixed settings are in research.py; no hyperparameter search. Select best non-dummy by selection average precision; no test-driven tuning.
- Fit logistic sigmoid calibration to raw log odds on calibration partition. Optimize F1 over thresholds 0.01–0.99 using threshold partition only, not a clinical decision rule. Report uncalibrated candidate comparisons at 0.5 separately from selected calibrated model at optimized threshold.
- Test metrics: ROC-AUC, average precision, Brier, F1, recall, precision, confusion matrix; ROC, PR, reliability curves. Bootstrap 200 patient-cluster samples for percentile intervals (conditional on fixed fitted model, not training variability). Increase resamples for final research if justified. Calibration may worsen performance; report that rather than claim improvement.
- Age and gender audit: report counts and metrics only when at least 50 encounters and at least 10 positive and 10 negative events. Descriptive, not statistical fairness certification. No causal interpretation. Permutation importance on selection data (five repeats, AP decrease); local median substitution is sensitivity analysis. Correlated features and out-of-distribution counterfactuals limit interpretation.
- Record dataset hash, software versions, seeds, partition counts and results. Keep holdout test untouched after planned evaluation. Any subsequent exploratory revisions require independent confirmation.

## Suggested thesis chapters
1. Introduction: motivation, scope, problem definition, objectives, research questions.
2. Literature review: readmission, imbalanced classification, calibration, model interpretation, patient grouping. Critically compare published studies rather than copy their scores.
3. Data and methodology: cohort diagram, data dictionary, missingness, patient grouping, protocol above, ethics and license.
4. System design: browser UI -> WSGI API -> model + SQLite session cases; separate offline research pipeline -> aggregate report and fitted estimator. Describe endpoint contracts, demo limitations and deployment.
5. Implementation and testing: screenshots from actual running app, reproducible commands, automated assertions, manual usability tests, response times measured locally.
6. Results: report real-data results after running pipeline; compare baseline, intervals, calibration and subgroup sample sizes. Synthetic experiment is software verification only. Do not invent values, participant results or clinical improvement.
7. Discussion: bias, data age, missing outside readmissions, selection effects, no external/temporal validation, limited features, no tuning, no prospective utility, privacy and security.
8. Conclusion: answer research questions within evidence; propose external validation, richer features, clinical collaboration, authenticated secure storage and formal governance.

## Sources and further study
- Strack et al. (2014), Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records. https://doi.org/10.1155/2014/781670
- UCI dataset DOI: https://doi.org/10.24432/C5230J
- Scikit-learn documentation: https://scikit-learn.org/stable/modules/calibration.html and https://scikit-learn.org/stable/modules/permutation_importance.html
- Render free hosting limits: https://render.com/docs/free

## Completion checklist
Run actual dataset, verify mapping/license, inspect missingness/ranges and population, record and critically interpret actual results, expand literature review, confirm supervisor requirements, complete browser and live deployment testing, measure performance and document author contributions/AI assistance under institutional policy. No claim of thesis submission or approval.
