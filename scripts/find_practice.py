"""List candidate sentences NOT in the 1,000 (or the practice set) that look positive,
so a few can be hand-picked as practice examples. Run from the repo root (about 8 minutes):
    py312 scripts/find_practice.py > practice_candidates.txt

Round 2 looks for what the practice set is still missing:
  ai_demand_down  weaker demand for AI products
  competition     competitive pressure ON the company (rivals' chips, customers' custom silicon)
  two_topics      one sentence that is positive on two topics, to show that several 1s are allowed
The round-1 searches (ai_demand_up, capex_up, capex_down, supply_limited) are kept for reference.
Keyword hits are only candidates: read each one against the guide before picking it.
competition and two_topics also search sentences the candidate filter skips (marked cand=0),
because most competition sentences in earnings releases do not use the filter's keywords.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from build_label_set import all_sentences, is_table, LABEL_DIR, _AI   # noqa: E402

N_SHOW = 8            # candidates printed per search
MAX_LEN = 400         # longer sentences make slow practice items (and is_table drops 400+)

_CHIPS = r'\b(?:chips?|silicon|semiconductor\w*|gpus?|accelerat\w*|ai|artificial intelligence)\b'
_WEAK = (r'(?:weak\w*|soft\w*|slow\w*|declin\w*|lower|decreas\w*|reduc\w*|digest\w*|paus\w*'
         r'|push\w* out|delay\w*|moderat\w*)')
_DEMAND = r'(?:demand|orders?|bookings?|spending|purchases?)'

# A sentence is listed under a search when every pattern in its list matches
SEARCHES = {
    # round 2: still missing from the practice set
    'ai_demand_down': [_AI, rf'{_WEAK}\W+(?:\w+\W+){{0,4}}?{_DEMAND}'
                            rf'|{_DEMAND}\W+(?:\w+\W+){{0,3}}?(?:weaken\w*|soften\w*|slow\w*|declin\w*|fell|decreas\w*)'],
    # broad on purpose (true positives are rare): rivals or alternatives, with a chip/AI word.
    # Pick pressure ON the company; a chip maker selling its own custom silicon is 0.
    'competition':    [_CHIPS, r'competit\w*|\brivals?\b|alternative (?:suppliers?|chips?|solutions?)'
                               r'|in-house|their own (?:chips?|silicon|accelerators?)'
                               r'|(?:lost|losing|loss of) (?:market )?share|share (?:loss|losses)|pricing pressure'],
    # round 1, kept for reference
    'ai_demand_up':   [r'(?:strong|record|growing|robust) demand.*\b(?:ai|accelerat|data center)'
                       r'|\b(?:ai|accelerat).*demand (?:grew|remain|exceed)'],
    'capex_up':       [r'(?:increas|rais|expand)\w* (?:our )?(?:capital expenditure|capex|capital spending)'],
    'capex_down':     [r'(?:reduc|lower|moderat|delay)\w* (?:our )?(?:capital expenditure|capex|capital spending)'],
    'supply_limited': [r'supply (?:constrain|tight|limit)|capacity constrain|shortage'],
}
TOPIC_SEARCHES = ['ai_demand_up', 'ai_demand_down', 'capex_up', 'capex_down', 'competition', 'supply_limited']

# The most common two-topic sentence: AI demand running ahead of supply (ai_demand_up + supply_limited)
DEMAND_OVER_SUPPLY = [_AI, r'demand\W+(?:\w+\W+){0,8}?(?:exceed\w*|outpac\w*|ahead of|outstrip\w*) (?:our )?(?:supply|capacity)'
                           r'|(?:supply|capacity) (?:constrain\w*|limit\w*|tight\w*)\W+(?:\w+\W+){0,8}?demand'
                           r'|(?:catch up with|keep up with) (?:\w+ ){0,3}demand']


df = all_sentences()
used = set(pd.read_csv(f'{LABEL_DIR}/to_label.csv')['sentence']) | \
       set(pd.read_csv(f'{LABEL_DIR}/practice.csv')['sentence'])
pool = df[~df['sentence'].isin(used) & (df['sentence'].str.len() < MAX_LEN)]
pool = pool[~pool['sentence'].map(is_table)].copy()
print(f'{len(pool):,} sentences outside the 1,000 and the practice set '
      f'({int(pool["candidate"].sum()):,} pass the candidate filter)')
ALL_SENTENCES = {'competition'}          # searched in every sentence; the rest only in candidates

hit = pd.DataFrame(index=pool.index)
for name, pats in SEARCHES.items():
    ok = pd.Series(True, index=pool.index)
    for p in pats:
        ok &= pool['sentence'].str.contains(p, case=False, regex=True)
    hit[name] = ok if name in ALL_SENTENCES else ok & pool['candidate']


def show(title, rows, extra=None):
    print(f'\n=== {title}: {len(rows)} matches ===')
    for i, r in rows.sample(min(N_SHOW, len(rows)), random_state=1).iterrows():
        tag = f'  (matches: {extra[i]})' if extra is not None else ''
        print(f"- [{r['Ticker']} {r['Date']}] cand={int(r['candidate'])} {r['sentence']}{tag}")


for name in SEARCHES:
    show(name, pool[hit[name]])

# Two-topic candidates: AI demand ahead of supply, or any sentence matching two topic searches
ok = pd.Series(True, index=pool.index)
for p in DEMAND_OVER_SUPPLY:
    ok &= pool['sentence'].str.contains(p, case=False, regex=True)
two = (hit[TOPIC_SEARCHES].sum(axis=1) >= 2) | ok
which = hit[TOPIC_SEARCHES].apply(lambda r: ', '.join(r.index[r]), axis=1).where(~ok, 'ai_demand_up + supply_limited?')
show('two_topics', pool[two], extra=which)
