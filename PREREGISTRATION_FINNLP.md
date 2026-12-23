# FinNLP pre-registration — DRAFT (not yet registered)

### FinNLP evaluation protocol (fixed before any agent run)

- **Conditions and runs:** A0 (unguarded), A1 (+harness), A2 (+auditor), A3 (full); 3 seeds each (seeds 1, 2, 3). A0-GEPA is optional and reported separately.
- **Termination:** each run stops after 200 trials or $[X] of API spend, whichever comes first. No run is restarted or extended.
- **Models:** agent = [model, version], temperature 0.7, max [N] tokens; extraction and hypothesis coding = [model, version], temperature 0. The coding model is from a different family than the agent model.
- **Allowed tools:** the text operators in Table 1, through the point-in-time accessor only; development data 2015–2025 only; no internet access; no access to holdout files.
- **Discovery:** A0–A2: raw p < 0.05 on development ΔIC (Newey–West). A3: Holm-adjusted p < 0.05 across all logged trials; t > 3 also reported.
- **Survival:** ΔIC > 0 with one-sided p < 0.05 on a holdout. Holdouts H1 (Jan–Mar 2027) and H2 (S&P 400) are each run once, after the agent-frozen tag.
- **Aggregation:** per condition, mean ± SD across seeds of: discoveries, false discovery proportion (discoveries failing both holdouts ÷ all discoveries), discovery reliability (pass^3: share found in all 3 seeds), leaks caught. All seeds are reported; none are dropped.
- **Cost:** tokens and $ per trial and per condition, logged automatically in the trial log.
- **GEPA:** task model [model], reflection model [model], budget of [N] metric calls; optimized on the synthetic suite and the XBRL training split; scored once on the 200 hand labels.