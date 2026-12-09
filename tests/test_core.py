from pathlib import Path
import numpy as np
import pytest
from quantile_analysis.settings import make_quantiles, quantile
from quantile_analysis.core import Candidate, rank_for_q, scan, q_label


def test_quantile_parser_and_range():
    assert quantile('Q95') == .95
    assert quantile('95%') == .95
    assert quantile(0.95) == .95
    assert quantile(99) == .99
    qs = make_quantiles({'mode':'range','start':.90,'end':.99,'step':.01,'values':[]})
    assert qs == [.90,.91,.92,.93,.94,.95,.96,.97,.98,.99]
    qs = make_quantiles({'mode':'list','values':['Q99',.9,.95,.9]})
    assert qs == [.90,.95,.99]


def test_quantile_invalid():
    for q in ['Q101', 0, 100, -1, 'nan']:
        with pytest.raises(ValueError):
            quantile(q)
    with pytest.raises(ValueError):
        make_quantiles({'mode':'range','start':.9,'end':.99,'step':0})


def test_strict_greater_and_ties():
    train = np.array([1,2,3,4,5], dtype=float)
    pool = [Candidate('b','B.jpg','/b/B.jpg',np.array([5.,3.,0.])),
            Candidate('a','A.jpg','/a/A.jpg',np.array([5.,3.,0.])),
            Candidate('c','C.jpg','/c/C.jpg',np.array([0.,0.,0.]))]
    tau, ranks = rank_for_q(train,pool, .5,2)
    assert tau == 3
    assert [r['image_id'] for r in ranks] == ['a','b','c']
    assert ranks[0]['score'] == pytest.approx(1/3)  # e > 3，非 >=
    assert [x['selected'] for x in ranks] == [True,True,False]
    scores, t, sel = scan(train,pool,[.5,.9],2)
    assert len(scores)==6
    assert sel[0]['rank_1']=='A.jpg'
    assert 'rank_1_id' in sel[0]
    assert t[1]['topk_margin'] is not None


def test_scores_nonincreasing_across_q():
    rng=np.random.default_rng(42)
    train=rng.normal(size=100)
    pool=[Candidate(str(i),str(i),f'/{i}.jpg',rng.normal(size=20)) for i in range(5)]
    scores,_,_=scan(train,pool,[.9,.95,.99],2)
    for c in pool:
        vals=[x['score'] for x in scores if x['image_id']==c.image_id]
        assert vals==sorted(vals,reverse=True)


def test_q_label():
    assert q_label(.9)=='Q90'
    assert q_label(.955)=='Q95.5'
