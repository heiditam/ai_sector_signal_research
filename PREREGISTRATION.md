# Pre-registration: v3 confirmatory analysis

**Registered:** 2026-11-27, before rescoring the 8-K filings with the new sentence splitter.
**Rule:** nothing below changes after new results are seen. Any change goes in the deviation log at the end, with its date and reason.

## 1. What had been seen before this date

- v3 daily-model results from runs with mixed settings (Nov 17, old-splitter scores, 2019–2025).
- A preliminary event study, primary horizon only, on old-splitter scores (2026-11-25). No signal was significant (smallest Holm-adjusted p = 0.22).
- An EODHD news coverage check for 2015–2025 (2026-11-27), described in section 3.
- One accidental 2026 holdout run (`outputs/v3/sealed/holdout_2026_accidental_run.csv`). Its results were not viewed.

Not seen: the 5- and 60-day event-study horizons, any 2015–2018 result, any result on the new-splitter scores, any 2026 result, and any S&P 400 data.

## 2. Sample

| | Range |
|---|---|
| Development | 2015-01-01 to 2025-12-31 |
| Price history loaded | from 2014-01-01 (the 52-week-high feature needs 252 prior days) |
| Filings loaded | from 2014-01-01 (so 2015 releases have a previous release to diff against) |
| Time holdout | 2026, sealed in `outputs/v3/sealed/` and used once, after this design is final |
| Stock holdout | S&P 400 constituents (snapshot 2026-11-27) that never appear in the S&P 500 history. Downloaded unopened and unscored, for the agent paper |

- Rows whose target window reaches into 2026 are dropped from development: the last 5 trading days of 2025 for the daily model, and any release whose event window ends in 2026 for the event study.
- **Universe:** point-in-time S&P 500 membership (Wikipedia change history, downloaded 2026-11-21). Stocks are included only on dates they were in the index. Removed stocks that yfinance cannot provide are missing, and the number missing will be reported.

## 3. Features

- **Price features:** returns over 1, 3, 5, 10 and 20 days; volatility over 5 and 20 days; 14-day RSI; return relative to SOXX and QQQ; volume spike; distance from the 52-week high.
- **Filing text:** Exhibit 99 of 8-K Item 2.02 releases, scored with zero-shot NLI (DeBERTa) and FinBERT using the new sentence splitter. Assigned to the first trading day whose 4 pm ET close comes after the SEC acceptance time.
- **News (EODHD):** used **from 2021-01-01 only**, and set to missing before that. The coverage check found news on 0–3% of weekdays before 2021 for typical stocks, compared with 31–63% from 2021 onward.
- All features are ranked as percentiles within GICS sector and date.

## 4. Daily model

- **Target:** 1 if the stock's return over the next 5 trading days beats its GICS sector median that day.
- **Model:** LightGBM with fixed seeds and pinned package versions (`requirements-lock.txt`).
- **Validation:** walk-forward, 5 folds, 21-day gap, 5-day purge, early stopping on the last 15% of each training window.
- **Primary test:** ΔIC = daily rank IC of the full model minus the price-only model, averaged over all development test days. Newey-West standard errors, two-sided, α = 0.05.
- **Secondary tests** (Holm correction within this family):
  - feature-group ablations;
  - what news adds, measured on test days from 2021 to 2025 only.

## 5. Event study (one row per earnings release)

- **Day D:** the first trading day whose 4 pm ET close comes after the filing's acceptance time.
- **Signals:** change since the company's previous release in `ai_demand_net`, `capex_net`, `ai_tone` and `ai_sentence_ratio`.
- **Controls:** announcement return (D to D+1), `ret_20d`, `vol_20d`.
- **Method:** Fama-MacBeth by calendar quarter on percentile ranks, Newey-West with 2 lags.
- **Primary:** sector-relative drift from D+2 to D+21. 4 tests, Holm, α = 0.05.
- **Secondary:** drift from D+2 to D+6 and from D+2 to D+61. 8 tests, Holm within this family.

## 6. Holdouts

- The 2026 holdout is run once, with the frozen model and code, after all development analyses above are complete. Results are reported whatever they show.
- The S&P 400 holdout is not opened until the agent paper's design is registered separately.

## Deviation log 

| Date | Change | Reason |
|---|---|---|
| 2026-11-27 | Universe: 600 tickers = 503 current members + 97 removed members whose yfinance prices cover ≥95% of their membership days (`scripts/build_universe.py`). 162 of 259 removed members are missing. Robustness check added: rerun the primary test on the 503 current members only. Sectors for the 97 entered by hand (current GICS structure). | yfinance has no usable prices for most delisted stocks. Measures how much survivorship bias affects results. |
| 2026-11-27 | 2026 holdout first sealed before the rescore, with old-splitter scores. It will be resealed after the rescore and the 2015 rebuild. | The split cell was run early. The 2026 data was not viewed. |
| 2026-11-28 | Added secondary test: daily-panel Fama-MacBeth. Every 5th trading day (non-overlapping 5-day returns), cross-sectional OLS of sector-relative fwd_5d on one text feature (ai_demand_net, capex_net, ai_tone, ai_sentence_ratio) plus controls (ret_5d, ret_20d, vol_20d, pct_from_52wk_high). All regressors are percentile ranks within sector and date, centered at 0. Mean slope tested with Newey-West (4 lags), two-sided; Holm across the 4 text features, α = 0.05. Robustness: repeat on the 503 current members only. | Standard finance test to report beside IC. Registered before any results on the new scores. |
| 2026-11-29 | The NLI threshold (currently 0.8) will be set by maximizing F1 on a random half of the human-labeled sentences, reported on the other half. If it changes, all filings are rescored before any confirmatory test is run. Labeling follows the AI Disclosure Labeling Guide v1.x; disagreements are resolved by discussion, with another annotator deciding ties.
| 2026-12-06 | data_cleaning_v3 and training_v3 were run on the old 2019–2025, 498-ticker panel with the new scores; results were not viewed. | Run before the rebuild; recorded for transparency.
| 2026-12-07 | Primary IC defined as the daily Spearman rank correlation between predicted probability and sector-relative fwd_5d. Pearson correlation with the binary label is reported as secondary, for comparison with v1. | Spearman on the continuous return uses more information than the binary label. Decided before any results on the new scores. |
| 2026-12-07 | Added secondary test: primary ΔIC and the event study repeated on 2023–2025. Holm correction within the secondary family. Dec 6 results were not viewed. | Tests whether any effect is concentrated after the ChatGPT launch. |
| 2026-12-07 | NLI threshold: one shared threshold for all six topics, chosen to maximize F1 on a random half of the human-labeled sentences and reported on the other half. If it differs from 0.8, all filings are rescored before any confirmatory test. | Validates the text features against human labels without fitting the threshold to returns. |
| 2026-12-07 | Labeling design: Heidi labels all 1,000 sampled sentences; five helpers each label a separate 200, assigned at random with a fixed seed, so every sentence is labeled twice. All six labelers first complete the same ~15 practice sentences, which are excluded from all results. Headline agreement is pooled first-pass Cohen's kappa per topic (Heidi vs. the second label, across all 1,000); each helper's kappa is reported as a check. Disagreements are settled by discussion between Heidi and that helper; if unresolved, a different helper decides. The NLI threshold is tuned on the settled labels. Labeling follows the AI Disclosure Labeling Guide v1.x. | Every label gets an independent check; batches of 200 keep each helper's time to about 2 hours and limit the effect of any one dropout. |
| 2026-12-07 | AA removed from the universe. | Its index membership predates its 2016 ticker change, so its price and filing history cannot be matched reliably. |
| 2026-12-07 | BLK, APA and BG have no earnings releases before they reorganized under a new SEC registrant (BLK Oct 2024, APA May 2021, BG Feb 2024), because filings are retrieved by the ticker's current registrant. Not fixed; their text features are zero before those dates. Reported as a limitation. | Retrieving the earlier registrants' filings would need new download code for 3 of 599 stocks. |
| 2026-12-07 | TROW furnished only its annual earnings release on Form 8-K before 2023 (checked on 2019 filings: one Item 2.02 filing, none at the quarterly earnings dates). Its quarterly releases before 2023 are not in the data. Reported as a limitation. | The releases were not filed on Form 8-K, so they cannot be retrieved from EDGAR filings. |
| 2026-12-07 | HAL placed earnings releases in the 8-K body rather than as Exhibit 99 before 2023 (checked on 2019 filings). Only Exhibit 99 is read, so these releases are not in the data. Not fixed; reported as a limitation. HAL is the only case checked. | Confirmed for one company. Fixing it later would require changing fetch_filings and refetching the affected companies.|
| 2026-12-07 | Filing coverage: 29 of 599 stocks have at least one full year in the index (200+ trading days) with fewer than three earnings releases on Form 8-K; together 114 of 4,888 stock-years (2.3%), mostly 2015–2018. Main causes: reorganization under a new SEC registrant (13 stocks), renamed companies whose index history belongs to a predecessor (4), filing style (HAL, TROW). To be recounted on the final panel after the rebuild. | Recorded so readers can judge how much missing text could affect the results. |
| 2026-12-07 | Daily-panel Fama–MacBeth (row of 2026-11-28): Newey–West lags (how many periods back the standard error checks for correlation between observations) raised from 4 to 12 since checking only 4 periods understates the uncertainty. | Text features change once per quarter, so slopes stay autocorrelated for about 12 five-day periods. Changed before viewing any results. |
| 2026-12-07 | Sector corrections for hand-entered removed members: TTD → Communication Services (was Information Technology), per S&P's July 2025 addition notice; ATI → Industrials, per its May 2025 GICS reclassification; AMTM confirmed Industrials. | Verified against S&P Dow Jones Indices and company announcements before the rebuild. |
| 2026-12-09 | NLI threshold (rows of 2026-11-29 and 2026-12-07), made precise: "F1" is micro-F1, pooled over every sentence × topic decision. Candidate thresholds 0.50 to 0.95 in steps of 0.05; on a tie, the lowest threshold is chosen. The tuning half is a random 50% of the settled sentences (seed 2026); precision, recall and F1 are reported on the other half for each topic and pooled, at both 0.8 and the chosen threshold (`scripts/build_label_set.py evaluate`). | One threshold must serve all six topics. Micro-F1 weights each labeled decision equally, so the few positives for rare topics do not swing the choice. Fixed before sampling. |
| 2026-12-09 | NLI threshold (row of 2026-12-09 above): the threshold changes from 0.8 only if the chosen threshold improves micro-F1 on the reporting half by at least 0.05; otherwise 0.8 is kept and no rescore is run. | Avoids a full rescore for a gain within noise. Fixed before any labeling. |
| 2026-12-10 | Label sampling revised before any labeling: candidates are split into keyword pools, each sampled at random (AI demand 120 of 453; supply 42 of 42, the whole pool; competition 80 of 233; capex with direction 120 of 4,002; other AI 100 of 4,586; rest 438 of 25,120, absorbing the supply shortfall; non-candidates 100). Each sentence's weight is pool size / number sampled. Threshold tuning and NLI precision/recall use weighted micro-F1 over candidate sentences (population estimates); unweighted figures are also reported; non-candidates are reported separately as filter misses. The original sample was never labeled and is kept in old_sample_2026-12-09/. | Under the first design about 1% of sentences looked like AI-demand claims, too few for agreement or F1. Pools were defined by keywords only, not model scores or returns. |
| 2026-12-11 | Added secondary test: primary ΔIC (full vs. price-only, same folds, Newey-West with 20 lags) with the sector-relative target built from the next 10 trading days instead of 5; purge between fit and validation raised to 10 days for this test. Holm correction within the secondary family. Run once, with the other confirmatory tests (`RUN_10D` in training_v3). | Prompted by the v1 result: at 10 days the v1 text ΔIC was 0.028 (p = 0.11) vs. 0.008 (p = 0.57) at 5 days. Filing text changes quarterly, so a longer window may suit it. No v3 results on the new scores were seen. |
| 2026-12-11 | Agreement reporting for rare topics: per-topic kappa is reported only when both labelers mark at least 10 positives for that topic; otherwise the positive counts and raw agreement are reported instead. Each helper's check is one kappa pooled over all six topics, not per topic. | Rare topics (competition, ai_demand_down, possibly supply_limited) may have few positives, and kappa on a handful of positives is unstable. Set before any labeling. |
| 2026-12-13 | Panel rebuilt on the 599-ticker point-in-time universe from 2015 (membership days only); news set to missing before 2021 and after 2026-11-06 (last news download); 2026 holdout resealed (new SHA256SUMS entry). | Planned rebuild; news cutoff set by data availability; no results viewed. |
| 2026-12-16 | Human labeling reduced before any real labels were collected (only practice sheets). The five-helper double-labeling design is dropped. NLI topics are validated instead by: (a) Heidi's blind labels on 200 sentences drawn at random (seed 2026) from the existing 1,000-sentence sample, with weights recomputed as pool size ÷ sentences drawn per pool; (b) capex direction against XBRL-reported capital spending; (c) a synthetic negation and direction test suite; (d) LLM vs. NLI agreement. The NLI threshold stays at the pre-registered 0.8 with no tuning. | A helper withdrew and the annotation time did not fit the schedule. Decided before any labels or v3 results were viewed. |
| 2026-12-18 | Lazy Prices similarity and AI-surprise (change) features are not added to the confirmatory design. If built later, they will be reported as exploratory and kept out of the Holm families. | Time constraints; avoids another rebuild and reseal of the 2026 holdout. Decided before any v3 return results were viewed. |