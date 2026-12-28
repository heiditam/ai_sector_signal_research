# NLI labeling protocol — v1

Created: 2026-12-28
Purpose: Assign entailment, neutral, or contradiction labels to sentences
for the FinNLP extraction comparison.

## Unit being labeled

Each item is one sentence paired with one fixed hypothesis. Judge only
whether that sentence supports, is unrelated to, or opposes that hypothesis.
Do not use the surrounding filing text, company knowledge, or later outcomes.

## Labels

- entailment: The sentence supports the hypothesis.
- contradiction: The sentence clearly states something incompatible with
  the hypothesis, including a clear opposite direction.
- neutral: The sentence neither supports nor clearly opposes the hypothesis.
  A topic mention alone is neutral when the hypothesis makes a directional claim.

## Rules

1. Read negation and direction literally. “Demand did not increase” contradicts
   a hypothesis that demand increased.
2. Treat hedged statements as entailment only when the sentence still asserts
   the hypothesis; a possibility or plan alone is neutral.
3. Do not infer causes, trends, or facts that the sentence does not state.
4. If the sentence is ambiguous, use neutral.
5. Do not change hypotheses or these rules after seeing model predictions.
6. If a rule or hypothesis must change, save a new version and keep the old one.

## Fixed hypotheses

- ai_demand_up: The sentence states that demand for AI products or services is increasing.
- ai_demand_down: The sentence states that demand for AI products or services is decreasing.
- capex_up: The sentence states that the company’s capital spending is increasing.
- capex_down: The sentence states that the company’s capital spending is decreasing.
- competition: The sentence states that competition is affecting the company.
- supply_limited: The sentence states that supply constraints are limiting the company’s ability to meet demand.

## Recordkeeping

Store each item’s ID, exact sentence, hypothesis ID, exact hypothesis text,
label, annotator, and labeling date. Keep AI-proposed labels separate from
the reviewed final labels.