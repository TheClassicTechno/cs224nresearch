import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_reversals():
    r = json.loads((ROOT / 'analysis/jan01/results.json').read_text())
    for tag, label in [('pre', 'Pretrained'), ('sft', 'SFT')]:
        cells = r[tag]['all']
        row = label + ' & ' + ' & '.join(f"{v['up']}/{v['down']}" for v in cells)
        for paper in ['SRW/acl_latex.tex', 'KDD/overleaf/main.tex','COLM/overleaf/main.tex']:
            assert row in (ROOT / paper).read_text()
        for j, v in enumerate(cells):
            for k in ['n', 'net', 'up', 'down']:
                assert v[k] == sum(r[tag][group][j][k] for group in
                                   ('unchanged', 'hit_then_finished', 'both_capped'))
            if j:
                mat = r[tag]['score_matrices'][j-1]
                assert sum(sum(row[2:]) for row in mat[:2]) == v['up']
                assert sum(sum(row[:2]) for row in mat[2:]) == v['down']
    x = r['contrasts']
    assert x['3_all']['contrast_count'] == 60
    assert x['3_both_extend_finish']['net'] == [[41, 44, 15], [28, 20, 15]]
    assert x['3_both_extend_finish_clean']['n'] == 485
    assert x['3_both_extend_finish_clean']['pp'] == 3.299
