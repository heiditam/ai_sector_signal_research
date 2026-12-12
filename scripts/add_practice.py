"""
Swap sentences in the practice set: drop some, add hand-picked ones, and update the answer
key to match. The set stays at N_PRACTICE sentences. Run from the repo root (about 8 minutes):
    py312 scripts/add_practice.py

Reads  outputs/v3/labels/practice.csv and practice_key.csv
Writes both files back, same ids in the same (shuffled) order. Nothing is written unless every
check passes.

Round 1 (commit 95b2ebb) added five positives and two near-misses. Round 2, below, fills the
gaps it left: no positive for ai_demand_down or competition, and no sentence with two topics.
To prepare a round: run scripts/find_practice.py, pick sentences, copy them EXACTLY as printed
into PICKED, and list the same number of ids in DROP.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from build_label_set import all_sentences, LABEL_DIR, N_PRACTICE   # noqa: E402
from score_filings import TOPICS                                    # noqa: E402

PRACTICE = f'{LABEL_DIR}/practice.csv'
KEY = f'{LABEL_DIR}/practice_key.csv'

# Round 2: zeros that teach the same lesson as another zero that stays.
# Suggested: p00 (BXP, capex footnote; p07 META stays as "capex amount, no direction"),
# p03 (TTD, AI mentioned but no demand; p02 AMD stays as the AI-without-demand example),
# and one of p01 (JKHY table) / p07 (META capex amount). Fill in your choice:
DROP = ['p00', 'p03', 'p01']

# sentence (exactly as printed by find_practice.py) -> (labels that are 1, explanation for the key)
# Aim for: one ai_demand_down = 1, one competition = 1, one sentence with two topics = 1.
PICKED = {
    "Despite the near term pause in demand from hyperscale customers the application of AI continues to accelerate.":
        (['ai_demand_down'], "ai_demand_down = 1: a pause in demand from hyperscale customers for the company's "
                             "data-center products. 'AI continues to accelerate' describes the industry, so ai_demand_up = 0."),
    "We continue to see strong demand in AI and core infrastructure and we ve been focused on accelerating capacity adding more than 3.8 gigawatts in the past 12 months.":
        (['ai_demand_up'], "ai_demand_up = 1: strong AI demand for the company's own services. "
                           "capex_up = 0: adding capacity is not stated as capital spending or investment."),
    "intense competition from online travel agencies suppliers search engines and emerging AI powered platforms":
        ([], "All 0: competition from AI-powered travel platforms is not competition from rival chips or "
             "alternative suppliers, and the sentence is an item in a risk-factor list (rule 5)."),
}

if not PICKED:
    sys.exit('PICKED is empty: run find_practice.py, choose sentences, and fill in DROP and PICKED.')
if len(DROP) != len(PICKED):
    sys.exit(f'DROP has {len(DROP)} ids but PICKED has {len(PICKED)} sentences; '
             f'they must match so the set stays at {N_PRACTICE}.')
bad = {s: v[0] for s, v in PICKED.items() if not set(v[0]) <= set(TOPICS)}
if bad:
    sys.exit(f'Unknown topic names (use {list(TOPICS)}): {bad}')

practice = pd.read_csv(PRACTICE)
key = pd.read_csv(KEY)
if not set(DROP) <= set(practice['id']):
    sys.exit(f'Not in practice.csv: {sorted(set(DROP) - set(practice["id"]))}. '
             f'If this round already ran, restore both files with `git checkout` before rerunning.')
already = [s for s in PICKED if s in set(practice['sentence'])]
if already:
    sys.exit(f'Already in the practice set: {already}')
used = set(pd.read_csv(f'{LABEL_DIR}/to_label.csv')['sentence'])
overlap = [s for s in PICKED if s in used]
if overlap:
    sys.exit(f'These are in the 1,000 to label and cannot be practice sentences: {overlap}')

df = all_sentences()
rows = df[df['sentence'].isin(PICKED)].drop_duplicates('sentence').set_index('sentence')
missing = [s for s in PICKED if s not in rows.index]
if missing:
    sys.exit(f'Not found (check copy-paste): {missing}')

# New ids continue after the highest id ever used, so old ids are never reused
start = max(int(i[1:]) for i in key['id']) + 1
new = rows.loc[list(PICKED), ['Ticker', 'Date', 'before', 'after']].reset_index()
new.insert(0, 'id', [f'p{start + i:02d}' for i in range(len(PICKED))])

# practice.csv: blank topic columns and notes for the new rows
blank = new.copy()
for col in practice.columns:
    if col not in blank:
        blank[col] = ''
out = pd.concat([practice[~practice['id'].isin(DROP)], blank[practice.columns]], ignore_index=True)
out = out.sample(frac=1, random_state=7 + start)        # mix the new rows in with the rest

# practice_key.csv: labels and explanations, same order as practice.csv
add = new.copy()
for t in TOPICS:
    add[t] = [int(t in PICKED[s][0]) for s in add['sentence']]
add['explanation'] = [PICKED[s][1] for s in add['sentence']]
key = pd.concat([key[~key['id'].isin(DROP)], add[key.columns]], ignore_index=True)
key = key.set_index('id').loc[out['id']].reset_index()

assert len(out) == len(key) == N_PRACTICE, (len(out), len(key))
out.to_csv(PRACTICE, index=False)
key.to_csv(KEY, index=False)

per_topic = key[list(TOPICS)].sum()
print(f'practice.csv and practice_key.csv now have {len(out)} sentences '
      f'(new: {", ".join(new["id"])}; dropped: {", ".join(DROP)})')
print('Positives per topic: ' + ', '.join(f'{t}={n}' for t, n in per_topic.items()))
print(f'Sentences with two or more topics: {int((key[list(TOPICS)].sum(axis=1) >= 2).sum())}')
