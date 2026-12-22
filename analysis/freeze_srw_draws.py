"""Regenerate the historical SRW resamples with NumPy 2.5.3."""
from pathlib import Path
import json
import numpy as np


def freeze():
    if np.__version__ != '2.5.3':
        raise RuntimeError("Use numpy==2.5.3 to regenerate the frozen draws")
    root = Path(__file__).resolve().parents[1] / "rescore_outputs"
    histogram = json.loads((root / 'srw_budget_clusters.json').read_text())
    samples = {}
    for exclude in (False, True):
        cells = np.array([r for r in histogram if not exclude or not r[0]], dtype=np.int64)
        counts = cells[:, -1]
        g = int(counts.sum())
        draws = np.random.default_rng(0).multinomial(g, counts/g, size=10000)
        samples[str(g)] = draws.astype(np.uint16)
        samples[str(g) + '_cells'] = cells
    np.savez_compressed(root / "srw_budget_draws.npz", **samples)


if __name__ == '__main__':
    freeze()
