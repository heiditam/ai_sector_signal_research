"""
Build, then evaluate, the hand-labeled sentence set for the AI-disclosure dataset.

Design (PREREGISTRATION.md, 2026-12-07): Heidi labels all 1,000 sampled sentences; five
helpers (A-E) each label a separate 200, assigned at random with a fixed seed, so every
sentence is labeled twice. All six labelers first do the same ~15 practice sentences, which
are never scored. Headline agreement is pooled first-pass Cohen's kappa per topic; each
helper's kappa is reported as a check. Disagreements are settled by discussion, and one
shared NLI threshold is tuned on the settled labels.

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
  random half of the sentences, and reports precision, recall and F1 on the other half. The
  threshold changes from THRESHOLD only if micro-F1 on the reporting half improves by at
  least MIN_F1_GAIN.

Run from the repository root. Uses the raw-text cache that score_filings.py already built,
and the same cleaning, sentence splitting and candidate filter, so the labels match exactly
what the model sees.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from score_filings import (TEXT_CACHE, TOPICS, THRESHOLD, NLI_MODEL, CANDIDATE_RE,      # noqa: E402
                           CAPEX_DOWN_KEYWORDS, COMPETITIVE_RISK_KEYWORDS,
                           clean_filing_text, split_sentences)

LABEL_DIR = 'outputs/v3/labels'
UNIVERSE_PATH = 'data/universe_2015.csv'
DEV_START = '2015-01-01'      # label development-period filings only (2015-2025);
DEV_END = '2026-01-01'        # the cache also holds 2014 and 2026 filings
SEED = 2026
MIN_F1_GAIN = 0.05            # move off THRESHOLD only if out-of-sample micro-F1 gains this much

N_RANDOM = 700                # candidate sentences, spread across sectors and years
N_RARE = 200                  # candidates that mention rarer topics, so each topic has positives
N_NONCAND = 100               # sentences the candidate filter skips, to measure what it misses
HELPERS = list('ABCDE')       # each gets a separate (N_RANDOM + N_RARE + N_NONCAND) / 5 = 200
N_PRACTICE = 15

TOPIC_COLS = list(TOPICS)
SHEET_COLS = ['id', 'Ticker', 'Date', 'before', 'sentence', 'after']

RARE_RE = '|'.join(CAPEX_DOWN_KEYWORDS + COMPETITIVE_RISK_KEYWORDS
                   + ['supply constrain', 'capacity constrain', 'shortage', 'allocation',
                      'slowing demand', 'weaker demand', 'softer demand', 'reduce capital'])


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


def stratified(df, n, rng):
    """About n rows, spread evenly over sector x year cells (small cells give what they have)."""
    cells = df.groupby(['sector', 'year'])
    per_cell = max(1, n // max(cells.ngroups, 1))
    picked = cells.apply(lambda g: g.sample(min(len(g), per_cell), random_state=rng.integers(1e9)))
    picked = picked.reset_index(drop=True)
    if len(picked) < n:                                               # top up from what is left
        rest = df[~df['sentence'].isin(picked['sentence'])]
        picked = pd.concat([picked, rest.sample(min(len(rest), n - len(picked)),
                                                random_state=rng.integers(1e9))])
    return picked.head(n)


def sample():
    rng = np.random.default_rng(SEED)
    os.makedirs(LABEL_DIR, exist_ok=True)
    existing = [p for p in [f'{LABEL_DIR}/to_label.csv'] + [helper_path(h) for h in HELPERS]
                if os.path.exists(p)]
    if existing:
        sys.exit(f'{existing[0]} already exists; move the old label files away before resampling.')

    df = all_sentences()
    cand, noncand = df[df['candidate']], df[~df['candidate']]
    print(f'{len(df):,} unique sentences, {len(cand):,} candidates')

    rare_pool = cand[cand['sentence'].str.contains(RARE_RE, case=False, regex=True)]
    rare = rare_pool.sample(min(len(rare_pool), N_RARE), random_state=SEED)
    rest = cand[~cand['sentence'].isin(rare['sentence'])]
    parts = [stratified(rest, N_RANDOM, rng).assign(stratum='random_candidate'),
             rare.assign(stratum='rare_topic_candidate'),
             noncand.sample(min(len(noncand), N_NONCAND), random_state=SEED).assign(stratum='non_candidate')]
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
    out[['id', 'stratum', 'sector', 'year', 'candidate', 'helper']].to_csv(
        f'{LABEL_DIR}/sample_key.csv', index=False)

    print(out['stratum'].value_counts().to_string())
    print(f'Wrote {len(sheet)} sentences to {LABEL_DIR}/to_label.csv')
    print('Helper batches: ' + ', '.join(f'{h}={n}' for h, n in out['helper'].value_counts()
                                          .sort_index().items()))

    # Practice set for the warm-up: separate from the labeled sentences, never scored
    unused = cand[~cand['sentence'].isin(out['sentence'])]
    practice = unused.sample(min(N_PRACTICE, len(unused)), random_state=SEED + 1)
    practice.insert(0, 'id', [f'p{i:02d}' for i in range(len(practice))])
    practice[SHEET_COLS].assign(**blank, notes='').to_csv(f'{LABEL_DIR}/practice.csv', index=False)
    print(f'Wrote {len(practice)} practice sentences to {LABEL_DIR}/practice.csv')


def kappa(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return np.nan if pe == 1 else (po - pe) / (1 - pe)


def prf(y, pred):
    """Precision, recall, F1. y and pred may be 2-D (sentences x topics): then micro-averaged."""
    tp = ((pred == 1) & (y == 1)).sum()
    p = tp / max(pred.sum(), 1)
    r = tp / max(y.sum(), 1)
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
    # "F1" here is micro-F1: pooled over every (sentence, topic) decision in the tuning half.
    rng = np.random.default_rng(SEED)
    tune = rng.random(len(labels)) < 0.5
    grid = np.round(np.arange(0.5, 0.96, 0.05), 2)
    y = labels[TOPIC_COLS].to_numpy()
    s = scores.loc[labels['id'], TOPIC_COLS].to_numpy()
    best = max(grid, key=lambda t: prf(y[tune], (s[tune] >= t).astype(int))[2])
    f1_cur = prf(y[~tune], (s[~tune] >= THRESHOLD).astype(int))[2]
    f1_best = prf(y[~tune], (s[~tune] >= best).astype(int))[2]
    adopted = best if f1_best - f1_cur >= MIN_F1_GAIN else THRESHOLD

    print(f'\nNLI vs. settled labels. One threshold for all topics, chosen by micro-F1 on '
          f'{tune.sum()} sentences, reported on the other {(~tune).sum()}.')
    print(f'  best threshold on tuning half = {best:.2f}; out-of-sample micro-F1 '
          f'{f1_best:.3f} vs. {f1_cur:.3f} at THRESHOLD = {THRESHOLD} '
          f'(gain {f1_best - f1_cur:+.3f}, needs >= {MIN_F1_GAIN})')
    print(f'  adopted threshold = {adopted:.2f}'
          + ('  -> differs from THRESHOLD: rescore all filings before any confirmatory test'
             if not np.isclose(adopted, THRESHOLD) else '  (unchanged)'))
    print(f'  {"topic":16s} {"positives":>9s} {"P@cur":>6s} {"R@cur":>6s} {"F1@cur":>6s} '
          f'{"P@best":>6s} {"R@best":>6s} {"F1@best":>7s}')
    rows = []
    for j, k in enumerate(TOPIC_COLS + ['ALL (micro)']):
        yj = y[~tune] if j == len(TOPIC_COLS) else y[~tune, j]
        sj = s[~tune] if j == len(TOPIC_COLS) else s[~tune, j]
        cur = prf(yj, (sj >= THRESHOLD).astype(int))
        bst = prf(yj, (sj >= best).astype(int))
        npos = (y if j == len(TOPIC_COLS) else y[:, j]).sum()
        print(f'  {k:16s} {npos:9d} {cur[0]:6.2f} {cur[1]:6.2f} {cur[2]:6.2f} '
              f'{bst[0]:6.2f} {bst[1]:6.2f} {bst[2]:7.2f}')
        rows.append({'topic': k, 'positives': npos, 'threshold_cur': THRESHOLD,
                     'P_cur': cur[0], 'R_cur': cur[1], 'F1_cur': cur[2],
                     'threshold_best': best, 'threshold_adopted': adopted, 'P_best': bst[0], 'R_best': bst[1], 'F1_best': bst[2]})
    pd.DataFrame(rows).to_csv(f'{LABEL_DIR}/nli_eval.csv', index=False)

    nc = labels[labels['stratum'] == 'non_candidate']
    if len(nc):
        hit = nc[TOPIC_COLS].any(axis=1).mean()
        print(f'\nCandidate filter: {hit:.0%} of {len(nc)} skipped sentences had a topic '
              f'(what the filter misses)')


if __name__ == '__main__':
    {'sample': sample, 'evaluate': evaluate}.get(
        sys.argv[1] if len(sys.argv) > 1 else '', lambda: sys.exit(__doc__))()
