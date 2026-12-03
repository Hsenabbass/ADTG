"""Regression probes for the M2.3 evidence adapter and time-bounded review passes."""

from types import SimpleNamespace
import unittest

import numpy as np

from m2_preprocessing import Mark, Settings, TypedPreprocessing
from m2_validator_dependency import probe as dependency_probe
from m2_validator_event_review import probe as review_probe
from m2_validator_arrival import NeighborValidator
from m2_validator_cross_relation import probe as cross_relation_probe
from m2_validator_delayed_graph import probe as delayed_graph_probe
from m2_validator_graph_stream import ProfileGraph, RoleHistory
from m2_validator_supported_review import probe as supported_probe
from m2_validator_dispatch import dispatch
from m2_validator_distinct_peers import probe as distinct_probe
from m2_validator_transitions import probe as transition_probe
from typed_evidence import Query


class ValidatorChecks(unittest.TestCase):
    def test_tiny_reference_matches_arrival_fallback(self):
        from m2_validator_finalists import local_distance
        from m2_validator_review import calibrated

        x = np.arange(18,dtype=float).reshape(-1,1)
        r = np.zeros(18,int)
        t = np.arange(18)
        model = NeighborValidator(["temporal:value"],x[:12],r[:12],t[:12],6)
        raw = local_distance(x,r,6,0,42)
        score = calibrated(raw[:6],raw[6:],r[6:12],r[12:])
        np.testing.assert_array_equal(score,model.score(["temporal:value"],x[12:],r[12:],t[12:]))
        self.assertEqual(model.support(0)["neighbors_used"],6)
        np.testing.assert_array_equal(score,0)

    def test_no_transition_comparison_without_competing_profiles(self):
        from m2_validator_graph_review import available_review
        from m2_validator_queue import daily_rank

        count = 180
        t = 60*np.arange(count)
        relation = np.zeros(count,int)
        source = np.tile([0,0,1,2,3,4],30)
        target = source.copy()
        source[140:150] = 100+np.arange(10)
        x = np.full((count,1),np.nan)
        block = dict(X=x,names=["context:empty"],relations=["r"],relation=relation,time=t,source=source,
                     target=target,cut=90,split=135)
        graph = ProfileGraph(block)
        late = slice(135,None)
        priority, available = graph.score_for_review(x[late],relation[late],t[late],source[late],target[late])
        self.assertGreater(np.ptp(priority),0)
        self.assertFalse(available.any())
        original = t[late].astype(float)
        revised = available_review(original,priority,available,relation[late],t[late])
        np.testing.assert_array_equal(revised,-daily_rank(original,t[late]))

    def test_bounded_queue_late_promotions_ties_and_retries(self):
        from m2_validator_graph_review import DailyReviewQueue, review

        rows = np.arange(120)
        base = rows % 9
        graph = (rows*7)%13
        tie = np.array([str(r) for r in rows])
        batch,_ = review(base, {"graph":graph}, rows, tie)
        expected = np.argsort(-batch["graph-10"])[:50]
        active = DailyReviewQueue()
        for r in rows[::-1]:
            for _ in range(2):
                active.offer(r, tie[r], base[r], graph[r])
            self.assertLessEqual(len(active.neighbors)+len(active.nominations),60)
        np.testing.assert_array_equal(active.selected(),expected)
        missing = DailyReviewQueue(budget=2,reserve=1)
        for r in rows[:3]:
            missing.offer(r,tie[r],base[r],None)
        self.assertEqual(missing.selected(),[2,1])

    def test_tail_gates_and_matched_nomination_counts(self):
        from m2_validator_earlier_period import gated_reserves
        from m2_validator_queue import daily_rank

        base = np.arange(200, dtype=float)
        source = np.zeros(200)
        target = np.zeros(200)
        source[:5] = 4
        target[1:3] = 4
        time = np.zeros(200, int)
        tie = np.arange(200)
        ranks, counts = gated_reserves(base, source, target, time, tie)
        self.assertEqual(counts[0], {"both":2, "either":5})
        self.assertTrue(np.all(ranks["both"][1:3]>=-2))
        self.assertTrue(np.all(ranks["either"][:5]>=-5))
        self.assertTrue(all(np.count_nonzero(v>=-50)==50 for v in ranks.values()))
        flat, counts = gated_reserves(base, source*0, target*0, time, tie)
        self.assertEqual(counts[0], {"both":0, "either":0})
        for values in flat.values():
            np.testing.assert_array_equal(values, -daily_rank(base, tie))

    def test_crossed_relation_allocations(self):
        from m2_validator_allocation import crossed_ranks

        base = np.array([5,4,3,2,1,0])
        graph = np.array([0,5,1,2,3,4])
        relation = np.array([0,0,1,1,1,1])
        ranks = crossed_ranks(base, graph, relation, np.zeros(6,int), np.arange(6), budget=2)
        for key, expected in {"neighbor-allocation-neighbor-order":[0,1], "neighbor-allocation-graph-order":[0,1],
                              "graph-allocation-graph-order":[1,5], "graph-allocation-neighbor-order":[0,2]}.items():
            np.testing.assert_array_equal(np.flatnonzero(ranks[key]>=-2), expected)

    def test_sparse_pair_addressing(self):
        time=np.array([1000,1100,1200,1500,1800,1800])
        rel=np.array([0,1,1,0,0,1])
        src=np.array([1,1,2,0,2,1])
        dst=np.array([0,0,1,2,2,1])
        names=("first","second")
        settings=Settings(0,(100,200,400,800))
        query=Query(np.array([1500,1799,1900,1900]),np.array([1,2,2,2]),np.array([0,2,2,0]))
        marks=(Mark("mark","first",np.array([0,1,0]),(0,1)),)
        outputs=[]
        for size in (4,100_000_000):
            index=SimpleNamespace(names=names,hosts=size,users=size)
            events=(time,rel,rel,src,dst+size,np.arange(len(time)))
            prep=TypedPreprocessing(index,events,settings,marks)
            self.assertEqual(prep.pair_keys is None,size==4)
            outputs.append(prep.summarize(query,np.zeros(4,int),{"mark":np.zeros(4,int)}))
        self.assertEqual(outputs[0][0],outputs[1][0])
        for a,b in zip(outputs[0][1],outputs[1][1],strict=True):
            np.testing.assert_array_equal(a,b)

    def test_review(self):
        review_probe()

    def test_declared_relation_with_no_history(self):
        names=("observed","empty")
        schema=SimpleNamespace(names=names,users=2,hosts=3)
        t=np.array([10,20,30])
        r=np.zeros(3,int)
        events=(t,r,r,np.array([0,1,0]),np.array([2,4,4]),np.arange(3))
        mark=Mark("activity","empty",np.empty(0),(0,1))
        prep=TypedPreprocessing(schema,events,Settings(0,(1,4,8,32)),(mark,))
        q=Query(np.array([31]),np.array([0]),np.array([2]))
        columns,values=prep.summarize(q,np.array([1]),{"activity":np.array([1])})
        structural=dict(zip(columns[0],values[0][0],strict=True))
        context=dict(zip(columns[2],values[2][0],strict=True))
        self.assertEqual(structural["empty/source/cumulative"],0.)
        self.assertEqual(structural["empty/source/cumulative_partners"],0.)
        self.assertEqual(context["empty/activity/available"],1.)
        self.assertTrue(np.isnan(context["empty/activity/pair/surprisal"]))

    def test_dependence(self):
        dependency_probe()

    def test_arrival_contract_and_sparse_relation(self):
        times=np.arange(256)
        names=("temporal:age","context:mark","structural:count")
        x=np.column_stack((times%17,np.where(times%5==0,np.nan,times%3),times))
        rel=(times%19==0).astype(int)
        model=NeighborValidator(names,x,rel,times,192)
        query=np.array([[5,0,9999],[40,np.nan,50],[5,0,0]],float)
        r=np.array([0,2,0])
        whole=model.score(names,query,r,np.array([300,300,301]))
        first=model.score(names,query[:1],r[:1],np.array([300]))
        np.testing.assert_array_equal(first,whole[:1])
        self.assertEqual(whole[0],whole[2])
        self.assertTrue(model.support(2)["pooled_fit"])
        self.assertTrue(model.support(1)["pooled_calibration"])
        with self.assertRaises(ValueError):
            model.score(names,query,r,np.array([256,255,256]))
        with self.assertRaises(ValueError):
            model.score(names[::-1],query,r,np.array([301,301,302]))

    def test_transition_timestamps_and_peer_overlap(self):
        transition_probe()
        distinct_probe()

    def test_cross_relation_and_deadline(self):
        cross_relation_probe()
        delayed_graph_probe()

    def test_graph_role_history_split_timestamp(self):
        times = np.array([1, 1, 1, 2, 3, 3, 6])
        endpoints = np.array([0, 0, 1, 0, 0, 0, 0])
        profiles = np.array([1, 2, 3, 2, 1, 1, 2])
        role = RoleHistory()
        first = role.observe(times[:1], endpoints[:1], profiles[:1])
        rest = role.observe(times[1:], endpoints[1:], profiles[1:])
        np.testing.assert_array_equal(np.r_[first[0], rest[0]], [-1, -1, -1, -2, 2, 2, 1])
        np.testing.assert_array_equal(np.r_[first[1], rest[1]], [0, 0, 0, 1, 1, 1, 3])

    def test_graph_streaming_pooled_and_tied(self):
        rng = np.random.default_rng(17)
        x = rng.normal(size=(360, 4))
        x[::5, 1] = np.nan
        t = np.arange(360)//2
        relation = np.zeros(360, int)
        relation[::11] = 1
        relation[300::7] = 2
        src, dst = rng.integers(0, 9, size=(2, len(t)))
        block = {"X": x, "names": ["context:x", "context:y", "temporal:z", "structural:w"],
                 "relation": relation, "relations": ("a", "b", "c"), "time": t,
                 "source": src, "target": dst, "cut": 200, "split": 300}
        full = ProfileGraph(block, components=3)
        split = ProfileGraph(block, components=3)
        with self.assertRaises(ValueError):
            full.score(x[299:300], relation[299:300], t[299:300], src[299:300], dst[299:300])
        def score(model, rows):
            return model.score(x[rows], relation[rows], t[rows], src[rows], dst[rows])
        expected = score(full, slice(300,None))
        got = np.concatenate([score(split, slice(i,i+1)) for i in range(300,360)], axis=1)
        np.testing.assert_array_equal(got, expected)
        self.assertTrue(np.isfinite(got).all())
        with self.assertRaises(ValueError):
            score(split, slice(300,302))

    def test_weak_profile_reference_and_flat_review(self):
        supported_probe()
        t = np.array([1, 2, 3])
        r = np.array([0, 0, 1])
        x = np.full((3, 1), np.nan)
        block = {"X": x, "names": ["context:field"], "relations": ["old", "new"],
                 "relation": r, "time": t, "source": r, "target": r, "cut": 1, "split": 2}
        model = ProfileGraph(block)
        output = model.score(x[2:], r[2:], t[2:], r[2:], r[2:])
        self.assertEqual(output.shape, (2, 1))
        self.assertTrue(np.isfinite(output).all())

    def test_irrevocable_dispatch(self):
        hours=3600
        t=np.arange(144)*600
        ids=np.arange(len(t))
        x=np.sin(ids)+7
        _,full,_=dispatch(t,ids,x,x[::-1])
        k=10*hours
        prefix=t<k
        _,earlier,_=dispatch(t[prefix],ids[prefix],x[prefix],x[::-1][prefix])
        for policy in ("hour-density","hour-graph","arrival-density","arrival-graph"):
            for a in (earlier[policy],full[policy]):
                self.assertEqual(len(a),50)
                self.assertTrue(np.all(a[:,1]>=t[a[:,0]]))
            np.testing.assert_array_equal(full[policy][full[policy][:,1]<k],earlier[policy][earlier[policy][:,1]<k])


if __name__=="__main__":
    unittest.main()
