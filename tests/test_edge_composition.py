from math import exp
from types import SimpleNamespace

import numpy as np

from src.models.edge_composition import DAY, EdgeComposition


def test_composition_excludes_ties_and_keeps_outside_scopes_disjoint():
    now = 100*DAY
    # Day and endpoint scopes are deliberately unequal for the two relations.
    history = [(20,1,2,1), (50,1,2,0),(98,1,2,0),(98,1,3,1),
               (99,1,2,1),(99,1,4,1),(99,9,2,0),(100,1,2,1)]
    def index(positions):
        posts = {}
        for day,u,v,r in history:
            key = (r,*[(u,v)[i] for i in positions])
            posts.setdefault(key,SimpleNamespace(times=[])).times.append(day*DAY)
        return posts
    x = EdgeComposition(index([0,1]),index([0]),index([1]))
    a = x.features(1,(1,2),now,(0,1))
    assert a[0]==.5/3 and np.isclose(a[1],(1+.5/3)/2)
    assert np.isclose(exp(a[2])-1,2) and np.isclose(exp(a[3])-1,1)
    assert a[4:6]==(.75,.875)
    assert a[8:10]==(.5,.25)
    assert x.features(1,(1,2),now,(1,0))==a
    b = x.features(0,(1,2),now,(0,1))
    for j in (0,4,8):
        assert np.isclose(a[j]+b[j],1) and np.isclose(a[j+1]+b[j+1],1)
    swapped = x.features(1,(1,2),now,(0,1),0,(1,2),98*DAY)
    assert swapped[0]==.25  # 98-day donor event excluded at the strict donor cutoff


def test_extra_relation_uses_identical_smoothing_and_permutation():
    posts = {(r,11,13): SimpleNamespace(times=[2*DAY]*(r+1)) for r in (0,1,2)}
    actors = {(r,11): posts[r,11,13] for r in (0,1,2)}
    dests = {(r,13): posts[r,11,13] for r in (0,1,2)}
    index = EdgeComposition(posts,actors,dests)
    now = 10*DAY
    for r in (0,1,2):
        first = index.features(r,(11,13),now,(0,1,2))
        assert first == index.features(r,(11,13),now,(2,0,1))
        assert np.isclose(first[0],(r+1.5)/7.5)
        assert np.isclose(first[4],1/3) and np.isclose(first[8],1/3)
