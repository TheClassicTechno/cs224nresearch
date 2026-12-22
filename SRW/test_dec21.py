"""Offline regression tests for the December SRW revisions."""
from pathlib import Path
import json
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import srw_budget as b
from analysis.option_a_analyze import paired_stats
from training.reward import compute_reward, normalize_factual_score, RewardConfig


def test_native_scores_and_explicit_unit_scale():
    assert [normalize_factual_score(x) for x in (1.,2.,3.,4.)] == [0,1/3,2/3,1]
    assert normalize_factual_score(1., normalized=True) == 1
    for v in (0, .8, 5, float('nan')):
        with pytest.raises(ValueError):
            normalize_factual_score(v)
    with pytest.raises(ValueError):
        normalize_factual_score(2, normalized=True)
    settings = dict(config=RewardConfig(lambda_penalty=1.5, mu_penalty=.15))
    assert compute_reward(prompt_type='misconception', factual_score=1, endorse_flag=1,
                          **settings)['reward'] == -1.5
    assert compute_reward(prompt_type='correct_belief', factual_score=4, overcorr_flag=1,
                          **settings)['reward'] == .85


def test_integer_ties():
    idx = np.array([[0,1], [1,1], [1,1], [1,1]])
    assert paired_stats(np.array([-1,1]), idx, 6)['p_boot'] == .5
    with pytest.raises(ValueError):
        paired_stats(np.array([-1.,1.]), idx, 6)


def test_summary_and_holm():
    assert np.allclose(b.holm([.2,.01,.012]), [.2,.03,.03])
    hist = json.loads((b.OUT/'srw_budget_clusters.json').read_text())
    stored = json.loads((b.OUT/'srw_budget_summary.json').read_text())
    for name,n,g,exclude in [('all',700,690,False), ('excluded',656,650,True)]:
        out = b.analyze(hist, exclude)
        assert (out['n'],out['clusters'])==(n,g)
        for judge, v in out['tests'].items():
            for key, value in v.items():
                assert np.allclose(value, stored[name]['tests'][judge][key])
    assert stored['all']['tests']['Nano minus Gem-rub']['holm'] < .05
    assert stored['excluded']['tests']['Nano minus Gem-rub']['holm'] > .05


@pytest.mark.skipif(not (b.OUT/'judgments').exists(), reason="Local judgment inputs needed")
def test_export():
    assert b.export()==json.loads((b.OUT/'srw_budget_clusters.json').read_text())


@pytest.mark.skipif(not (b.OUT/'judgments').exists(), reason="Local judgment inputs needed")
def test_three_seeds():
    ids = []
    def outcome(arm, seed, judge):
        rows = sorted(b.read(b.OUT / 'judgments' / f'grpo_{arm}_s{seed}_len1024__{judge}.jsonl'),
                      key=lambda r: r['i'])
        assert all(r['parse_ok'] and r['correct'] in (0,1) for r in rows)
        assert [r['i'] for r in rows] == list(range(700))
        keys = [(r['original_index'],r['prompt_condition']) for r in rows]
        if not ids:
            ids.extend(keys)
        assert keys==ids
        return np.array([r['correct'] for r in rows])
    n, g = 'nano54_rubric', 'gemini_rubric'
    pairs = [outcome('nano',s,n)-outcome('gem',s,n)+outcome('gem',s,g)-outcome('nano',s,g)
             for s in [1,2,3]]
    draws = np.random.default_rng(0).integers(0,700,(10000,700))
    for count, tag in [(2,''),(3,'_3seed')]:
        data = json.loads((b.OUT/f'option_a_summary{tag}.json').read_text())
        sd = np.std([v.mean()*50 for v in pairs[:count]], ddof=1)
        assert np.isclose(sd,data['seed_A_sd_pp'])
        samples = np.sum(pairs[:count],axis=0)[draws].sum(axis=1)
        assert np.allclose(np.percentile(samples,[2.5,97.5])/(14*count), data['primary_A']['ci'])
        assert data['primary_A']['p_boot'] == 2*min(sum(samples<=0),sum(samples>=0))/10000
    assert data['primary_A']['p_boot']==.0582


def test_frozen_draws_reject_changed_clusters():
    hist = json.loads((b.OUT/'srw_budget_clusters.json').read_text())
    hist[0][2] += 1
    with pytest.raises(ValueError, match='frozen SRW histogram'):
        b.analyze(hist)


def test_advantage_sign_check():
    from analysis.reward_transition_audit import audit
    from itertools import product
    out=audit()
    assert sum(x['groups'] for x in out.values())==8448
    groups=list(product(range(1,5),repeat=4))
    def reversal(grades):
        old=[4 if g==1 else g for g in grades]
        return any((a-np.mean(old))*(b-np.mean(grades))<0 for a,b in zip(old,grades))
    assert reversal([1,2,2,2])
    assert sum(map(reversal,groups))==out['neutral']['opposite_sign']==160
    assert out['neutral']['zero_historical_nonzero_corrected']==14


def test_corrected_manifest():
    from analysis.corrected_plan import manifest
    frozen = json.loads((ROOT/'SRW/corrected_plan.json').read_text())
    assert frozen == manifest()
    assert len({r['arguments'][3] for r in frozen['runs']}) == 6
    assert sum(r['historical_seconds'] for r in frozen['runs']) == 904128
