"""List candidate sentences NOT in the 1,000 (or the practice set) that look positive,
so a few can be hand-picked as practice examples. Run from the repo root:
    py312 scripts/find_practice.py
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from build_label_set import all_sentences, LABEL_DIR   # noqa: E402

df = all_sentences()
used = set(pd.read_csv(f'{LABEL_DIR}/to_label.csv')['sentence']) | \
       set(pd.read_csv(f'{LABEL_DIR}/practice.csv')['sentence'])
pool = df[df['candidate'] & ~df['sentence'].isin(used) & (df['sentence'].str.len() < 300)]

patterns = {
    'ai_demand_up':   r'(strong|record|growing|robust) demand.*\b(ai|accelerat|data center)'
                      r'|\b(ai|accelerat).*demand (grew|remain|exceed)',
    'capex_up':       r'(increas|rais|expand)\w* (our )?(capital expenditure|capex|capital spending)',
    'supply_limited': r'supply (constrain|tight|limit)|capacity constrain|shortage',
    'capex_down':     r'(reduc|lower|moderat|delay)\w* (our )?(capital expenditure|capex|capital spending)',
}
for topic, pat in patterns.items():
    hits = pool[pool['sentence'].str.contains(pat, case=False, regex=True)]
    print(f'\n=== {topic}: {len(hits)} matches ===')
    for _, r in hits.sample(min(6, len(hits)), random_state=1).iterrows():
        print(f"- [{r['Ticker']} {r['Date']}] {r['sentence']}")