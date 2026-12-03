"""Empirical upper-tail dependence on a sparse tree of validator questions."""

import numpy as np
from scipy.stats import rankdata


class JointTail:
    """Count 2D upper orthants exactly using a range-count index on the second coordinate."""

    def __init__(self, x, y):
        order = np.argsort(x, kind="stable")
        self.x = x[order]
        self.y = np.unique(y)
        codes = np.searchsorted(self.y, y[order])
        self.levels = []
        for bit in reversed(range(len(self.y).bit_length())):
            zero = (codes & (1 << bit)) == 0
            prefix = np.r_[0, np.cumsum(zero, dtype=np.int32)]
            self.levels.append((bit, prefix))
            codes = np.r_[codes[zero], codes[~zero]]

    def count(self, x, y):
        lo = np.searchsorted(self.x, x)
        hi = np.full_like(lo, len(self.x))
        total = hi-lo
        code = np.searchsorted(self.y, y)
        smaller = np.zeros_like(lo)
        for bit, prefix in self.levels:
            high = (code & (1 << bit)) != 0
            left, right = prefix[lo], prefix[hi]
            smaller += np.where(high, right-left, 0)
            lo = np.where(high, prefix[-1]+lo-left, left)
            hi = np.where(high, prefix[-1]+hi-right, right)
        return total-smaller


def spanning_edges(x):
    """Maximum-weight forest using absolute Spearman correlation on jointly present rows."""
    candidates = []
    for i in range(x.shape[1]):
        for j in range(i):
            ok = np.isfinite(x[:,[i,j]]).all(axis=1)
            if ok.sum() < 30:
                continue
            ranks = rankdata(x[ok][:,[i,j]], axis=0)
            if ranks.std(axis=0).min() == 0:
                continue
            weight = abs(np.corrcoef(ranks.T)[0,1])
            if weight > .05:
                candidates.append((-weight,j,i))
    parents = list(range(x.shape[1]))
    def root(k):
        while parents[k] != k:
            k = parents[k]
        return k
    result = []
    for weight,j,i in sorted(candidates):
        a,b = root(i),root(j)
        if a!=b:
            parents[a]=b
            result.append((i,j,-weight))
    return result


def empirical_tree(reference, values):
    """Composite anomaly score from marginal tails and pairwise dependence adjustments."""
    marginal=np.zeros_like(values,dtype=float)
    for j in range(reference.shape[1]):
        ref=np.sort(reference[np.isfinite(reference[:,j]),j])
        avail=np.isfinite(values[:,j])
        if len(ref)>=30:
            exceed=len(ref)-np.searchsorted(ref,values[avail,j])
            marginal[avail,j]=np.log1p(len(ref))-np.log1p(exceed)
    flat=marginal.sum(axis=1)
    tree=flat.copy()
    edges=spanning_edges(reference)
    for i,j,_ in edges:
        keep=np.isfinite(reference[:,[i,j]]).all(axis=1)
        active=np.isfinite(values[:,[i,j]]).all(axis=1)
        x,y=reference[keep][:,[i,j]].T
        a,b=values[active][:,[i,j]].T
        n=len(x)
        px=(1+n-np.searchsorted(np.sort(x),a))/(1+n)
        py=(1+n-np.searchsorted(np.sort(y),b))/(1+n)
        count=JointTail(x,y).count(a,b)
        independent=px*py
        # Eight pseudo-observations shrink the empirical tail toward independent marginals.
        joint=(1+count+8*independent)/(n+1+8)
        tree[active]-=np.log(joint/independent)
    return flat,tree,edges


def probe():
    rng=np.random.default_rng(42)
    a,b=rng.integers(0,15,size=(2,511))
    x,y=rng.integers(-2,18,size=(2,250))
    expected=np.array([np.sum((a>=i)&(b>=j)) for i,j in zip(x,y,strict=True)])
    np.testing.assert_array_equal(JointTail(a,b).count(x,y),expected)
    train=rng.normal(size=(16000,2))
    train=np.column_stack((train,train[:,0]))
    query=np.array([[2.,0.,2.],[2.,2.,0.],[2.,np.nan,np.nan],[np.nan,np.nan,np.nan]])
    flat,stable,edges=empirical_tree(train,query)
    assert edges and flat[0]>stable[0] and stable[1]>stable[0]
    assert stable[2]==flat[2] and stable[3]==0
    assert not spanning_edges(np.ones((12,3)))


if __name__=="__main__":
    probe()
    print("Exact counts, duplicate, complementary, missing and low-support probes passed")
