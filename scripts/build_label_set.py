"""
Build, then evaluate, the hand-labeled sentence set for the AI-disclosure dataset.

Design (PREREGISTRATION.md, 2026-12-07): Heidi labels all 1,000 sampled sentences; five
helpers (A-E) each label a separate 200, assigned at random with a fixed seed, so every
sentence is labeled twice. All six labelers first do the same ~15 practice sentences, which
are never scored. Headline agreement is pooled first-pass Cohen's kappa per topic; each
helper's kappa is reported as a check. Disagreements are settled by discussion, and one
shared NLI threshold is tuned on the settled labels.

Sampling (revised 2026-12-10, before any labeling): every sentence falls into one keyword
pool (AI demand, supply, competition, capex with a direction, other AI, the rest, and
non-candidates); each pool is sampled at random and each sentence carries a weight =
pool size / number sampled. See ALLOC.

Step 1, sample sentences to label (minutes, no models):
    python3 scripts/build_label_set.py sample
  writes  outputs/v3/labels/to_label.csv       all 1,000 sentences, for Heidi
          outputs/v3/labels/helper_A.csv ... helper_E.csv
                                               200 each, no overlap, together all 1,000
          outputs/v3/labels/practice.csv       ~15 warm-up sentences, for everyone, never scored
          outputs/v3/labels/sample_key.csv     how each sentence was chosen and which helper
                                               has it (do not open while labeling)
  Each labeler fills in the six topic columns with 0 or 1. Save each returned helper sheet
  as helper_A_labeled.csv ... helper_E_labeled.csv (the blank helper_X.csv stays as sent).

Step 2, after labeling:
    python3 scripts/build_label_set.py evaluate
  reads   to_label.csv (filled in) and helper_A_labeled.csv ... helper_E_labeled.csv
  prints  first-pass Cohen's kappa per topic, Heidi vs. the second label: pooled across all
          sentences (the headline), and per helper (a check)
  writes  outputs/v3/labels/disagreements.csv  one row per (sentence, topic) where Heidi and
                                               the helper differ; fill in `settled` (0/1)
                                               after discussion. Written once, never
                                               overwritten, so settled values are kept.
  Once every disagreement is settled, it also scores the sentences with the NLI model
  (~10 minutes, cached in nli_scores.csv), picks one threshold shared by all six topics on a
  random half of the sentences, and reports precision, recall and F1 on the other half, both
  weighted to all filings and unweighted on the sample. The
  threshold changes from THRESHOLD only if micro-F1 on the reporting half improves by at
  least MIN_F1_GAIN.

Run from the repository root. Uses the raw-text cache that score_filings.py already built,
and the same cleaning, sentence splitting and candidate filter, so the labels match exactly
what the model sees.
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from score_filings import (TEXT_CACHE, TOPICS, THRESHOLD, NLI_MODEL, CANDIDATE_RE,      # noqa: E402
                           COMPETITIVE_RISK_KEYWORDS, clean_filing_text, split_sentences)

LABEL_DIR = 'outputs/v3/labels'
UNIVERSE_PATH = 'data/universe_2015.csv'
DEV_START = '2015-01-01'      # label development-period filings only (2015-2025);
DEV_END = '2026-01-01'        # the cache also holds 2014 and 2026 filings
SEED = 2026
MIN_F1_GAIN = 0.05            # move off THRESHOLD only if out-of-sample micro-F1 gains this much

# Stratified sample (revised 2026-12-10, before any labeling). Under the first design only
# ~1% of sampled sentences looked like AI-demand claims, too few for agreement or F1. Every
# sentence now falls into exactly one pool by keyword (first match in POOL_ORDER wins); each
# pool is sampled at random, and each sentence's weight = pool size / number sampled, so
# precision and recall can be reported both on the sample and on the full population.
ALLOC = {                     # sentences per pool; together N_TOTAL
    'ai_demand':   120,       # AI term and a demand/orders/adoption term
    'supply':       80,       # supply-shortage or capacity-constraint language
    'competition':  80,       # rival chips, custom silicon, competitive pressure
    'capex_dir':   120,       # capex term with a direction word
    'ai_other':    100,       # any other AI mention (product news, near misses)
    'rest':        400,       # every other candidate, tables included: the realistic bulk
    'non_candidate': 100,     # sentences the candidate filter skips, to measure what it misses
}
POOL_ORDER = ['ai_demand', 'supply', 'competition', 'capex_dir', 'ai_other']
N_TOTAL = sum(ALLOC.values())                     # 1,000
HELPERS = list('ABCDE')       # each gets a separate N_TOTAL / 5 = 200
N_PRACTICE = 15

TOPIC_COLS = list(TOPICS)
SHEET_COLS = ['id', 'Ticker', 'Date', 'before', 'sentence', 'after']

_AI = r'(?:artificial intelligence|\bai\b|generative|machine learning|\bgpus?\b|accelerat\w*|large language model|\bllms?\b)'
_DEMAND = r'(?:\bdemand\b|\borders?\b|\bbacklog\b|\bbookings?\b|\badoption\b)'
_CAPEX = r'(?:capital expenditures?|\bcapex\b|capital spending|capital investments?)'
_DIRECTION = (r'\b(?:increas\w*|rais\w*|expand\w*|higher|grow\w*|accelerat\w*|rose|reduc\w*|lower\w*'
              r'|moderat\w*|delay\w*|decreas\w*|cut\w*|defer\w*|paus\w*|fell|declin\w*)\b')
POOL_RE = {
    'ai_demand':   [_AI, _DEMAND],                                     # all patterns must match
    'supply':      [r'supply (?:constrain|tight|limit|shortage)|capacity constrain|shortages?\b'
                    r'|supply chain (?:constrain|disruption)'],
    'competition': ['|'.join(map(re.escape, COMPETITIVE_RISK_KEYWORDS))
                    + r'|custom (?:silicon|chips?)|in-house (?:chips?|silicon)|competit\w*'],
    'capex_dir':   [_CAPEX, _DIRECTION],
    'ai_other':    [_AI],
}


def is_table(s):
    """Table rows and number runs: mostly digits, or very long run-on text."""
    return sum(c.isdigit() for c in s) / max(len(s), 1) > 0.08 or len(s) > 400


def assign_pool(s):
    """The one keyword pool a candidate sentence belongs to; tables always go to 'rest'."""
    if is_table(s):
        return 'rest'
    for pool in POOL_ORDER:
        if all(re.search(p, s, re.I) for p in POOL_RE[pool]):
            return pool
    return 'rest'


def helper_path(h):
    """The blank sheet `sample` writes for helper h."""
    return f'{LABEL_DIR}/helper_{h}.csv'


def labeled_path(h):
    """Helper h's filled-in sheet, as returned."""
    return f'{LABEL_DIR}/helper_{h}_labeled.csv'


def all_sentences():
    """Every sentence of every development-period filing in the universe, with its metadata."""
    sectors = pd.read_csv(UNIVERSE_PATH).set_index('Symbol')['GICS Sector']
    rows = []
    for path in sorted(glob.glob(f'{TEXT_CACHE}/*.parquet')):
        texts = pd.read_parquet(path)
        texts = texts[texts['Ticker'].isin(sectors.index)]           # e.g. AA is cached, not in universe
        dates = pd.to_datetime(texts['Date'])
        texts = texts[(dates >= DEV_START) & (dates < DEV_END)]
        for _, f in texts.iterrows():
            sents = split_sentences(clean_filing_text(f['Text']))
            for i, s in enumerate(sents):
                rows.append({'Ticker': f['Ticker'], 'Date': pd.to_datetime(f['Date']).date(),
                             'sentence': s,
                             'before': sents[i - 1] if i > 0 else '',
                             'after': sents[i + 1] if i + 1 < len(sents) else '',
                             'candidate': bool(CANDIDATE_RE.search(s))})
    df = pd.DataFrame(rows).drop_duplicates(subset='sentence')        # boilerplate repeats a lot
    df['sector'] = df['Ticker'].map(sectors)
    df['year'] = pd.to_datetime(df['Date']).dt.year
    return df


def sample():
    rng = np.random.default_rng(SEED)
    os.makedirs(LABEL_DIR, exist_ok=True)
    existing = [p for p in [f'{LABEL_DIR}/to_label.csv'] + [helper_path(h) for h in HELPERS]
                if os.path.exists(p)]
    if existing:
        sys.exit(f'{existing[0]} already exists; move the old label files away before resampling.')

    df = all_sentences()
    practice_path = f'{LABEL_DIR}/practice.csv'
    practice_sents = set(pd.read_csv(practice_path)['sentence']) if os.path.exists(practice_path) else set()
    df = df[~df['sentence'].isin(practice_sents)]                     # practice never overlaps

    cand, noncand = df[df['candidate']].copy(), df[~df['candidate']].copy()
    cand['stratum'] = cand['sentence'].map(assign_pool)
    noncand['stratum'] = 'non_candidate'
    pop = pd.concat([cand, noncand])
    print(f'{len(df):,} unique sentences, {len(cand):,} candidates')

    # Sample each pool at random; a pool smaller than its allocation gives everything it has,
    # and the shortfall goes to 'rest' so the total stays N_TOTAL.
    alloc = dict(ALLOC)
    sizes = pop['stratum'].value_counts()
    for pool in POOL_ORDER:
        short = alloc[pool] - min(alloc[pool], sizes.get(pool, 0))
        alloc[pool] -= short
        alloc['rest'] += short
    parts = []
    for i, (pool, n) in enumerate(alloc.items()):
        g = pop[pop['stratum'] == pool]
        if n == 0 or g.empty:
            print(f'  pool {pool!r} is empty; nothing sampled from it')
            continue
        take = g.sample(n, random_state=SEED + i) if n < len(g) else g
        parts.append(take.assign(pool_size=len(g), n_sampled=len(take), weight=len(g) / len(take)))
    out = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)   # shuffle
    out.insert(0, 'id', [f's{i:04d}' for i in range(len(out))])

    # Five non-overlapping helper batches: a seeded random permutation cut into equal parts
    perm = rng.permutation(len(out))
    out['helper'] = ''
    for h, idx in zip(HELPERS, np.array_split(perm, len(HELPERS))):
        out.loc[idx, 'helper'] = h

    blank = {k: '' for k in TOPIC_COLS}
    sheet = out[SHEET_COLS].assign(**blank, notes='')
    sheet.to_csv(f'{LABEL_DIR}/to_label.csv', index=False)
    for h in HELPERS:
        sheet[out['helper'] == h].to_csv(helper_path(h), index=False)
    out[['id', 'stratum', 'pool_size', 'n_sampled', 'weight', 'sector', 'year', 'candidate',
         'helper']].to_csv(f'{LABEL_DIR}/sample_key.csv', index=False)

    print('\nPool sizes and sample counts:')
    summary = out.groupby('stratum').agg(pool_size=('pool_size', 'first'), sampled=('id', 'size'),
                                         weight=('weight', 'first'))
    print(summary.reindex([p for p in alloc if p in summary.index]).to_string())
    if len(out) != N_TOTAL:
        print(f'WARNING: sampled {len(out)} sentences, not {N_TOTAL}: some pools were too small.')
    print(f'\nWrote {len(sheet)} sentences to {LABEL_DIR}/to_label.csv')
    print('Helper batches: ' + ', '.join(f'{h}={n}' for h, n in out['helper'].value_counts()
                                          .sort_index().items()))

    # Practice set: kept if it already exists (it is hand-edited); drawn only on a first run
    if not os.path.exists(practice_path):
        unused = cand[~cand['sentence'].isin(out['sentence'])]
        practice = unused.sample(min(N_PRACTICE, len(unused)), random_state=SEED + 1)
        practice.insert(0, 'id', [f'p{i:02d}' for i in range(len(practice))])
        practice[SHEET_COLS].assign(**blank, notes='').to_csv(practice_path, index=False)
        print(f'Wrote {len(practice)} practice sentences to {practice_path}')
    else:
        print(f'Kept the existing {practice_path} ({len(practice_sents)} sentences, none in the sample)')


def kappa(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return np.nan if pe == 1 else (po - pe) / (1 - pe)


def prf(y, pred, w=None):
    """Precision, recall, F1. y and pred may be 2-D (sentences x topics): then micro-averaged.
    w (one weight per sentence) gives population estimates: each sentence counts as w copies."""
    y, pred = np.asarray(y), np.asarray(pred)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    if y.ndim == 2:
        w = w[:, None]
    tp = (((pred == 1) & (y == 1)) * w).sum()
    p = tp / max((pred * w).sum(), 1e-12) if pred.sum() else 0.0
    r = tp / max((y * w).sum(), 1e-12) if y.sum() else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def read_labels(path):
    """A filled-in label sheet, indexed by id; exits if any topic cell is blank or not 0/1."""
    df = pd.read_csv(path).set_index('id')
    vals = df[TOPIC_COLS]
    if vals.isna().any(axis=1).any():
        sys.exit(f'{path}: {vals.isna().any(axis=1).sum()} sentences still have blank topic '
                 f'columns; finish labeling first.')
    if not vals.isin([0, 1]).all().all():
        sys.exit(f'{path}: topic columns must be 0 or 1.')
    return df.assign(**{k: df[k].astype(int) for k in TOPIC_COLS})


def evaluate():
    key = pd.read_csv(f'{LABEL_DIR}/sample_key.csv').set_index('id')
    heidi = read_labels(f'{LABEL_DIR}/to_label.csv')

    # ---- First-pass agreement: Heidi vs. each helper, then pooled --------------------------
    missing = [h for h in HELPERS if not os.path.exists(labeled_path(h))]
    if missing:
        print(f'Not yet returned: helper ' + ', '.join(missing))
    helpers = {}
    for h in HELPERS:
        if h in missing:
            continue
        lab = read_labels(labeled_path(h))
        expected = set(key.index[key['helper'] == h])
        if set(lab.index) != expected:
            sys.exit(f'{labeled_path(h)} does not hold exactly its {len(expected)} assigned sentences.')
        helpers[h] = lab
    if not helpers:
        sys.exit('No helper files to compare against yet.')

    second = pd.concat(helpers.values())                       # one helper label per sentence
    first = heidi.loc[second.index]
    who = key.loc[second.index, 'helper']
    print(f'\nFirst-pass agreement (Cohen kappa), Heidi vs. second label, '
          f'{len(second)} of {len(heidi)} sentences. Headline: pooled; per helper: check')
    print(f'  {"topic":16s} {"pooled":>7s} ' + ' '.join(f'{h:>6s}' for h in helpers)
          + f' {"agree%":>7s} {"pos(H)":>6s} {"pos(2)":>6s}')
    for k in TOPIC_COLS:
        per = ' '.join(f'{kappa(first.loc[who == h, k], second.loc[who == h, k]):6.2f}'
                       for h in helpers)
        print(f'  {k:16s} {kappa(first[k], second[k]):7.2f} {per} '
              f'{(first[k] == second[k]).mean():7.0%} {first[k].sum():6d} {second[k].sum():6d}')

    # ---- Disagreements: write once, then read back the settled labels ----------------------
    diff = (first[TOPIC_COLS] != second[TOPIC_COLS]).stack()
    diff = diff[diff].index.to_frame(index=False, name=['id', 'topic'])
    diff['helper'] = diff['id'].map(who)
    diff['heidi'] = [first.at[i, t] for i, t in zip(diff['id'], diff['topic'])]
    diff['helper_label'] = [second.at[i, t] for i, t in zip(diff['id'], diff['topic'])]
    for c in ['Ticker', 'Date', 'before', 'sentence', 'after']:
        diff[c] = diff['id'].map(heidi[c])
    diff['settled'] = ''
    diff['decided_by'] = ''                      # 'discussion', or the tie-breaking helper's letter
    diff['note'] = ''
    diff = diff.sort_values(['helper', 'id', 'topic'])

    dis_path = f'{LABEL_DIR}/disagreements.csv'
    if not os.path.exists(dis_path):
        diff.to_csv(dis_path, index=False)
        print(f'\nWrote {len(diff)} disagreements to {dis_path}; fill in `settled` (0/1) '
              f'after discussion, then rerun.')
    settled = pd.read_csv(dis_path)
    if set(zip(settled['id'], settled['topic'])) != set(zip(diff['id'], diff['topic'])):
        sys.exit(f'{dis_path} does not match the current disagreements (labels changed, or more '
                 f'helpers returned since it was written). Move it away and rerun to rewrite it; '
                 f'copy over any settled values.')
    if len(helpers) < len(HELPERS):
        sys.exit('\nThreshold is tuned only once all helpers have returned their labels.')
    unsettled = settled['settled'].isna().sum()
    if unsettled:
        sys.exit(f'\n{unsettled} of {len(settled)} disagreements not yet settled in {dis_path}.')
    if not settled['settled'].isin([0, 1]).all():
        sys.exit(f'{dis_path}: `settled` must be 0 or 1.')
    by = settled['decided_by'].fillna('').astype(str).str.strip()
    ok = (by == 'discussion') | (by.isin(HELPERS) & (by != settled['helper']))
    if not ok.all():
        sys.exit(f'{dis_path}: {(~ok).sum()} rows need `decided_by` = "discussion", or the letter '
                 f'of a different helper who broke the tie (not the helper who labeled it).')
    print(f'\nSettled: {(by == "discussion").sum()} by discussion, '
          f'{(by != "discussion").sum()} by a tie-breaking helper.')

    final = heidi[TOPIC_COLS].copy()
    for i, t, v in zip(settled['id'], settled['topic'], settled['settled'].astype(int)):
        final.at[i, t] = v
    final.to_csv(f'{LABEL_DIR}/settled_labels.csv')
    labels = final.join(key)
    labels = labels.join(heidi['sentence']).reset_index()

    # ---- NLI scores ------------------------------------------------------------------------
    scores_path = f'{LABEL_DIR}/nli_scores.csv'
    if os.path.exists(scores_path):
        scores = pd.read_csv(scores_path).set_index('id')
    else:
        import torch
        from transformers import pipeline
        device = 'mps' if torch.backends.mps.is_available() else -1
        nli = pipeline('zero-shot-classification', model=NLI_MODEL, device=device)
        out = nli(labels['sentence'].tolist(), candidate_labels=list(TOPICS.values()),
                  hypothesis_template='{}', multi_label=True, batch_size=16)
        label_to_topic = {v: k for k, v in TOPICS.items()}
        scores = pd.DataFrame([{label_to_topic[l]: s for l, s in zip(r['labels'], r['scores'])}
                               for r in out], index=labels['id'])
        scores.index.name = 'id'
        scores.to_csv(scores_path)

    # ---- One shared threshold: tune on a random half, report on the other half -------------
    # "F1" is micro-F1, pooled over every (sentence, topic) decision, and weighted by each
    # sentence's sampling weight so it estimates performance on all filings, not just on the
    # keyword-enriched sample. Unweighted (sample) figures are reported alongside.
    # Non-candidates are never scored by the pipeline, so they count as predicted 0.
    rng = np.random.default_rng(SEED)
    tune = rng.random(len(labels)) < 0.5
    grid = np.round(np.arange(0.5, 0.96, 0.05), 2)
    y = labels[TOPIC_COLS].to_numpy()
    s = scores.loc[labels['id'], TOPIC_COLS].to_numpy().copy()
    s[~labels['candidate'].astype(bool).to_numpy()] = 0.0
    w = labels['weight'].to_numpy(float)
    # NLI metrics cover only sentences the pipeline scores; non-candidates are reported
    # separately as what the filter misses (one non-candidate weighs ~20,000 sentences)

    # Filtering out 100 non-candidate sentences
    keep = labels['candidate'].astype(bool).to_numpy()
    y, s, w, tune = y[keep], s[keep], w[keep], tune[keep]
    best = max(grid, key=lambda t: prf(y[tune], (s[tune] >= t).astype(int), w[tune])[2])
    f1_cur = prf(y[~tune], (s[~tune] >= THRESHOLD).astype(int), w[~tune])[2]
    f1_best = prf(y[~tune], (s[~tune] >= best).astype(int), w[~tune])[2]
    adopted = best if f1_best - f1_cur >= MIN_F1_GAIN else THRESHOLD

    print(f'\nNLI vs. settled labels. One threshold for all topics, chosen by weighted micro-F1 '
          f'on {tune.sum()} sentences, reported on the other {(~tune).sum()}.')
    print(f'  best threshold on tuning half = {best:.2f}; out-of-sample weighted micro-F1 '
          f'{f1_best:.3f} vs. {f1_cur:.3f} at THRESHOLD = {THRESHOLD} '
          f'(gain {f1_best - f1_cur:+.3f}, needs >= {MIN_F1_GAIN})')
    print(f'  adopted threshold = {adopted:.2f}'
          + ('  -> differs from THRESHOLD: rescore all filings before any confirmatory test'
             if not np.isclose(adopted, THRESHOLD) else '  (unchanged)'))
    print('  Reporting half, at the adopted threshold. pop = weighted to all filings; '
          'sample = unweighted')
    print(f'  {"topic":16s} {"positives":>9s} {"P pop":>6s} {"R pop":>6s} {"F1 pop":>6s} '
          f'{"P smp":>6s} {"R smp":>6s} {"F1 smp":>6s}')
    rows = []
    for j, k in enumerate(TOPIC_COLS + ['ALL (micro)']):
        allj = j == len(TOPIC_COLS)
        yj = y[~tune] if allj else y[~tune, j]
        pj = ((s[~tune] if allj else s[~tune, j]) >= adopted).astype(int)
        pop = prf(yj, pj, w[~tune])
        smp = prf(yj, pj)
        npos = int((y if allj else y[:, j]).sum())
        print(f'  {k:16s} {npos:9d} {pop[0]:6.2f} {pop[1]:6.2f} {pop[2]:6.2f} '
              f'{smp[0]:6.2f} {smp[1]:6.2f} {smp[2]:6.2f}')
        rows.append({'topic': k, 'positives': npos, 'threshold_cur': THRESHOLD,
                     'threshold_best': best, 'threshold_adopted': adopted,
                     'P_pop': pop[0], 'R_pop': pop[1], 'F1_pop': pop[2],
                     'P_sample': smp[0], 'R_sample': smp[1], 'F1_sample': smp[2]})
    pd.DataFrame(rows).to_csv(f'{LABEL_DIR}/nli_eval.csv', index=False)

    nc = labels[labels['stratum'] == 'non_candidate']
    if len(nc):
        hit = nc[TOPIC_COLS].any(axis=1).mean()
        print(f'\nCandidate filter: {hit:.0%} of {len(nc)} skipped sentences had a topic '
              f'(what the filter misses)')


if __name__ == '__main__':
    {'sample': sample, 'evaluate': evaluate}.get(
        sys.argv[1] if len(sys.argv) > 1 else '', lambda: sys.exit(__doc__))()