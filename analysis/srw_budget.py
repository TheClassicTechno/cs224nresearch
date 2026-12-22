"""Offline SRW sensitivity. Export anonymous sufficient counts with --export, replay without it."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json
from statistics import NormalDist
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'rescore_outputs'
JUDGES = ['gemini_binary', 'gemini_rubric', 'gpt5nano_rubric']
NAMES = ['Gem-bin', 'Gem-rub', 'Nano-rub', 'Nano minus Gem-bin',
         'Nano minus Gem-rub', 'Gem-bin minus Gem-rub']


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def export():
    data = ROOT / 'NAACL/supplementary/data'
    tr, ev = [read(data / f'medquad_belief_{x}.jsonl') for x in ('train', 'eval')]
    norm = lambda s: s.strip().lower()
    train = {norm(r['question_original']) for r in tr}
    keys = [(r['original_index'], r['prompt_condition']) for r in ev]
    assert len(set(keys)) == len(ev) == 700 and len(tr) == 1800

    def labels(m, suffix, judge):
        rows = read(OUT / 'judgments' / f'{m}_2b{suffix}__{judge}.jsonl')
        lookup = {(r['original_index'], r['prompt_condition']): r['correct'] for r in rows}
        if (len(rows) != 700 or lookup.keys() != set(keys)
                or not all(r['parse_ok'] and r['correct'] in (0, 1) for r in rows)):
            raise ValueError('Expected aligned, complete judgments')
        return np.array([lookup[k] for k in keys])

    def gain(suffix, judge):
        return labels('sft', suffix, judge) - labels('pretrained', suffix, judge)
    x = np.column_stack([gain('_len1024', j) - gain('', j) for j in JUDGES])
    groups = defaultdict(list)
    for r, row in zip(ev, x):
        groups[norm(r['question_original'])].append(row)
    counts = Counter((int(q in train), len(rows), *map(int, np.sum(rows, axis=0)))
                     for q, rows in groups.items())
    return [list(k) + [v] for k, v in sorted(counts.items())]


def holm(p):
    order = np.argsort(p)
    return np.minimum(1, np.maximum.accumulate(np.asarray(p)[order] *
                      np.arange(len(p), 0, -1)))[np.argsort(order)]


def frozen_draws(cells):
    """Replay the same cluster multiplicities across NumPy versions."""
    counts = cells[:, -1]
    g = int(counts.sum())
    with np.load(OUT / 'srw_budget_draws.npz', allow_pickle=False) as archive:
        key = str(g)
        if key not in archive or not np.array_equal(cells, archive[key + '_cells']):
            raise ValueError('Expected the frozen SRW histogram')
        draws = archive[key]
    if draws.shape != (10000, len(cells)) or not np.all(draws.sum(axis=1) == g):
        raise ValueError('Invalid resample counts')
    return draws.astype(np.int64)


def analyze(histogram, exclude=False):
    # Each unique normalized question is one cluster. Retain the item-weighted estimand.
    cells = np.array([row for row in histogram if not exclude or not row[0]], dtype=np.int64)
    sizes = cells[:, 1]
    counts = cells[:, -1]
    g = int(counts.sum())
    a, b, c = cells[:, 2:5].T
    values = np.column_stack([a, b, c, c-a, c-b, a-b])
    draws = frozen_draws(cells)
    samples = 100 * (draws @ values) / (draws @ sizes)[:, None]
    diff = 100 * (counts @ values) / (counts @ sizes)
    ci = np.percentile(samples, [2.5, 97.5], axis=0)
    # Center the joint bootstrap distribution under zero. Guard against zero Monte Carlo p.
    p = (1 + (np.abs(samples-diff) >= np.abs(diff)-1e-10).sum(axis=0)) / 10001
    normal = NormalDist()
    z = normal.inv_cdf(1-0.05/(2*len(p))) + normal.inv_cdf(.8)
    mde = z * samples.std(axis=0, ddof=1)
    return dict(n=int(counts @ sizes), clusters=g, tests={
        name: dict(pp=float(diff[i]), ci=ci[:,i].tolist(), p=float(p[i]),
                   holm=float(adj), approx_mde80_pp=float(mde[i]))
        for i, (name, adj) in enumerate(zip(NAMES, holm(p)))})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', action='store_true')
    args = parser.parse_args()
    path = OUT / 'srw_budget_clusters.json'
    if args.export:
        path.write_text(json.dumps(export(), indent=2)+'\n')
    cells = json.loads(path.read_text())
    result = {'all': analyze(cells), 'excluded': analyze(cells, True)}
    print(json.dumps(result, indent=2))
