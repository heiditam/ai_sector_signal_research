"""
Rebuild the practice set: drop redundant all-zero sentences, add hand-picked ones,
and update the answer key to match. Run once from the repo root:
    py312 scripts/add_practice.py

Reads  outputs/v3/labels/practice.csv and practice_key.csv
Writes both files back (15 sentences each, same ids, shuffled order).
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from build_label_set import all_sentences, LABEL_DIR   # noqa: E402
from score_filings import TOPICS                        # noqa: E402

PRACTICE = f'{LABEL_DIR}/practice.csv'
KEY = f'{LABEL_DIR}/practice_key.csv'

# Redundant zeros: five of the six tables (p01 stays as the table example),
# a second product description (p02 stays) and a second capex amount (p07 stays).
DROP = ['p05', 'p08', 'p10', 'p11', 'p14', 'p06', 'p12']

# sentence (exactly as printed) -> (labels that are 1, explanation for the answer key)
PICKED = {
    "Looking ahead we expect continued strong demand for our AI data center and long haul solutions "
    "giving us confidence in surpassing million in quarterly revenue by June 2026 or earlier.":
        (['ai_demand_up'], "ai_demand_up = 1: strong demand for the company's own AI data-center products, "
                           "stated as specific guidance (rule 4)."),
    "As we look ahead to Q4 AI related test demand remains robust across compute networking and memory segments.":
        (['ai_demand_up'], "ai_demand_up = 1: 'remains robust' is a current condition of strong demand "
                           "for the company's AI-related products."),
    "The company expects to maintain positive cash flow even while increasing capital expenditures "
    "to between billion and billion for 2023.":
        (['capex_up'], "capex_up = 1: higher capex guidance. Capex topics cover any capital spending, not only AI."),
    "Further we expect lower capital spending than in 2022 while increasing overall production "
    "and more notably oil production as compared to 2022.":
        (['capex_down'], "capex_down = 1: the company expects lower capital spending. Higher production "
                         "is not capex, so capex_up stays 0."),
    "In addition to chip shortages recent COVID 19 outbreaks have been weighing on our supply chain "
    "and factory operations.":
        (['supply_limited'], "supply_limited = 1: chip shortages are holding back the company's own "
                             "operations; supply_limited covers any industry."),
    "The Enterprise business saw strong demand from the technology healthcare and life sciences sectors "
    "as well as from hyperscale data center clients.":
        ([], "All 0: strong demand from data-center clients, but no AI link is stated (rule 6)."),
    "The result reflects our commercial momentum on continuing underlying demand disciplined operational "
    "execution and a moderate easing in chip supply constraints.":
        ([], "All 0: supply constraints are easing, not holding results back."),
}

practice = pd.read_csv(PRACTICE)
if not set(DROP) <= set(practice['id']):
    sys.exit('Some DROP ids are already gone: this script has probably run before. '
             'Restore practice.csv with `git checkout` before rerunning.')
practice = practice[~practice['id'].isin(DROP)]

df = all_sentences()
rows = df[df['sentence'].isin(PICKED)].drop_duplicates('sentence').set_index('sentence')
missing = [s for s in PICKED if s not in rows.index]
if missing:
    sys.exit(f'Not found (check copy-paste): {missing}')

used = set(pd.read_csv(f'{LABEL_DIR}/to_label.csv')['sentence'])
overlap = [s for s in PICKED if s in used]
if overlap:
    sys.exit(f'These are in the 1,000 to label and cannot be practice sentences: {overlap}')

# new ids p15, p16, ... in the order listed above
new_ids = [f'p{15 + i:02d}' for i in range(len(PICKED))]
new = rows.loc[list(PICKED), ['Ticker', 'Date', 'before', 'after']].reset_index()
new.insert(0, 'id', new_ids)
for col in practice.columns:
    if col not in new:
        new[col] = ''                                   # blank topic columns and notes
out = pd.concat([practice, new[practice.columns]], ignore_index=True)
out = out.sample(frac=1, random_state=7)                # mix positives in with the zeros
out.to_csv(PRACTICE, index=False)
print(f'practice.csv now has {len(out)} sentences')

# answer key: drop the removed ids, add the new ones with labels and explanations
if os.path.exists(KEY):
    key = pd.read_csv(KEY)
    key = key[~key['id'].isin(DROP)]
    add = new[['id', 'Ticker', 'Date', 'before', 'sentence', 'after']].copy()
    for t in TOPICS:
        add[t] = [int(t in PICKED[s][0]) for s in add['sentence']]
    add['explanation'] = [PICKED[s][1] for s in add['sentence']]
    key = pd.concat([key, add[key.columns]], ignore_index=True)
    key = key.set_index('id').loc[out['id']].reset_index()   # same order as practice.csv
    key.to_csv(KEY, index=False)
    print(f'practice_key.csv now has {len(key)} rows '
          f'({int(key[list(TOPICS)].to_numpy().sum())} positive labels)')
else:
    print(f'No {KEY} found: save the answer key there and rerun, or add the new rows by hand.')