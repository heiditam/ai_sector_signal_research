# FinNLP 2027 Pre-registration
**Status:** Draft — Not yet registered  
**Protocol version:** 0.2  
**Target submission:** April 16, 2027

## 1. Research objective

This study investigates whether guardrailed LLM agents can improve the extraction of financially meaningful signals from SEC 8-K filings and whether the resulting signals have measurable predictive value for subsequent equity returns.

The study evaluates:
1. The incremental contribution of an agent harness and auditor to extraction and research quality.
2. The reliability and reproducibility of discoveries across independent random seeds.
3. The robustness of discovered signals across temporal and cross-sectional holdouts.
4. The computational and financial costs associated with agent-based research.

## 2. Experimental conditions

Four experimental conditions will be evaluated:

| Condition | Configuration |
|---|---|
| A0 | Unguarded agent baseline |
| A1 | Agent with harness and execution guardrails |
| A2 | A1 plus independent auditor |
| A3 | Full agent configuration, including all guardrails and auditing components |

Each condition will be evaluated using three random seeds: 1, 2, and 3.

A0-GEPA may additionally be evaluated as an exploratory condition. Its results will be reported separately and will not be combined with the primary A0–A3 comparisons.

The agent configuration, prompts, tools, and evaluation criteria will be version-controlled.

## 3. Models and inference parameters

**Agent model**
- Provider: OpenAI
- Model family: GPT
- Exact API model ID and snapshot: [TO BE PINNED]
- Temperature: 0.7
- Maximum output tokens: [TO BE SPECIFIED]

**Extraction and hypothesis-coding model**
- Provider: [TO BE SELECTED]
- Model family: [TO BE SELECTED]
- Exact API model ID and snapshot: [TO BE PINNED]
- Temperature: 0
- Maximum output tokens: [TO BE SPECIFIED]

The extraction and hypothesis-coding model must belong to a different model family from the agent model.

All model identifiers, API parameters, prompt versions, and execution dates will be recorded. Model substitutions will not be made silently. Any substitution will be documented as a protocol deviation.

## 4. Data and tool access

The agent will operate only on the approved research dataset and permitted text operators listed in Table 1.

- Development period: 2015–2025.
- Data access: point-in-time accessor only.
- Internet access: prohibited during agent execution.
- Holdout access: prohibited during development and optimization.
- Direct access to raw holdout files: prohibited.
- All data transformations must preserve point-in-time availability.

The permitted operators and their input/output specifications will be enumerated in Table 1 before the first registered agent run.

The experiment will preserve the existing temporal leakage controls, including the 21-day purge gap where applicable.

## 5. Run budget and termination

Each run will terminate when either of the following occurs:

- 200 trials have been completed; or
- Cumulative API expenditure reaches $[X].

Whichever condition occurs first will determine termination.

Runs will not be restarted, extended, or selectively repeated because of unfavorable results.

Failed trials, invalid outputs, tool errors, and incomplete executions will remain in the trial log. Their treatment in each metric will be specified before the first registered run.

Total expenditure and trial counts will be reported by condition and seed.

## 6. Discovery criteria

A discovery is defined as a candidate financial signal that satisfies the pre-specified development-period evaluation criteria.

The primary discovery statistic will be the change in information coefficient (ΔIC), calculated relative to the designated baseline.

Statistical significance will be assessed using Newey–West-adjusted inference.

**Provisional discovery rules:**

- A0–A2: raw p < 0.05 on development ΔIC.
- A3: Holm-adjusted p < 0.05 across the pre-specified family of logged trials.
- The corresponding t-statistic will also be reported, with t > 3 identified as an additional robustness indicator.

The exact definition of ΔIC, the baseline, return horizon, IC aggregation frequency, and Newey–West lag selection will be frozen before the registered runs.

All attempted trials, including unsuccessful discoveries, will be retained in the analysis.

## 7. Holdout evaluation

Two holdout evaluations will be conducted after the agent-frozen tag has been committed.

**H1 — Temporal holdout**
- Period: January–March 2027.
- Purpose: evaluate temporal generalization beyond the development period.
- Access: one evaluation after the freeze.

**H2 — Cross-sectional holdout**
- Universe: S&P 400.
- Purpose: evaluate generalization beyond the original development universe.
- Access: one evaluation after the freeze.

A signal passes a holdout if it satisfies both:

- ΔIC > 0.
- One-sided p < 0.05 using the pre-specified Newey–West procedure.

Each holdout will be evaluated once. No prompt changes, model changes, threshold adjustments, or agent modifications will be permitted after holdout access.

The precise construction of H1 and H2, including sample eligibility, overlap controls, and return-label availability, will be documented before the agent freeze.

## 8. Aggregation and reporting

For each condition, results will be aggregated across the three seeds.

The following metrics will be reported as mean ± standard deviation:

- **Discoveries:** Number of candidate signals satisfying the discovery criteria.
- **False discovery proportion:** Number of discoveries failing both holdouts divided by the total number of discoveries.
- **Discovery reliability (pass³):** Share of discoveries independently recovered across all three seeds.
- **Leaks caught:** Number of detected leakage attempts or violations.

All three seeds will be reported. No seed will be excluded because of unfavorable performance.

Where a denominator is zero, the corresponding metric will be reported as not applicable rather than assigned an arbitrary value.

Results will also include per-seed metrics and the distribution of discovery outcomes across conditions.

## 9. Cost and computational efficiency

The following will be logged automatically:

- Input tokens per trial.
- Output tokens per trial.
- Total tokens per trial.
- API expenditure per trial.
- Total API expenditure per condition.
- Number of completed and failed trials.
- Execution duration.

Cost will be reported both per trial and per experimental condition.

## 10. GEPA optimization

GEPA will be evaluated as an optimization component.

- Task model: [TO BE PINNED]
- Reflection model: [TO BE PINNED]
- Optimization budget: [N] metric calls.
- Optimization data: synthetic test suite and XBRL training split.
- Evaluation data: 200 hand-labeled examples, subject to confirmation of the final annotation count and split.

The hand-labeled evaluation set will not be used for optimization or prompt selection.

GEPA's final configuration will be evaluated once on the designated hand-labeled evaluation set.

The optimization procedure, metric definition, stopping conditions, and selected configuration will be logged.

## 11. Statistical analysis

The primary analysis will compare the performance of A0–A3 under the pre-specified evaluation protocol.

The study will report:

- Mean and standard deviation across seeds.
- Per-seed discovery counts and ΔIC.
- Newey–West-adjusted test statistics and p-values.
- Holm-adjusted p-values where applicable.
- Holdout survival rates.
- Discovery reliability.
- API and token costs.

All statistical tests, correction procedures, and comparison families will be specified before examining final evaluation results.

Exploratory analyses will be explicitly labeled as exploratory and will not be presented as confirmatory findings.

## 12. Exclusions and protocol deviations

No run, seed, trial, or candidate discovery will be removed solely because it produces unfavorable results.

Invalid outputs, API failures, data-access errors, and incomplete runs will be documented.

Any deviation from the registered protocol—including model substitution, changes to the prompt, altered thresholds, or modifications to data access—will be recorded with:

- Date of deviation.
- Reason for deviation.
- Affected runs and conditions.
- Whether the deviation occurred before or after holdout access.
- Expected implications for interpretation.

## 13. Freeze and reproducibility

Before holdout evaluation, the following will be frozen and version-controlled:

- Agent model and exact model version.
- Extraction and coding model versions.
- Agent architecture and guardrails.
- Prompts and extraction schema.
- Tool definitions and permitted operators.
- Evaluation metrics and statistical procedures.
- Final candidate-selection rules.

The frozen configuration will be identified using a Git commit hash and an `agent-frozen` tag.

All run logs, model outputs, configuration files, and evaluation results will be retained to support reproducibility.

**Registration status:** Not yet registered. This document remains a draft until the outstanding parameters are finalized and the protocol is formally timestamped.