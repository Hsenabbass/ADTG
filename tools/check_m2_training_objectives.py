"""Controlled equality, gradient, and counterexample checks for M2 training objectives."""

import unittest

import numpy as np
import pandas as pd
import torch

from check_matched_r import frame
from file_context import DAY, HOUR
from file_context_order import ACTIONS
import matched_r_training as tgn
import three_relation_study as study
from m2_preprocessing import Mark, Settings, TypedPreprocessing
from m2_preprocessing_sampler import sampler_components
from run_m2_forest_hybrids import assert_matched_tapes
from m2_relation_examples import balance_directions, previous_clock_plan, previous_relation_plan
from m2_training_confidence import joint_mark_confidence, mark_confidence, timing_confidence, weighted_penalty, within_relation_penalty
from m2_training_objectives import OBJECTIVES, ObjectiveTGN, anchored_penalty, centered_pair
from probe_m2_frozen_objectives import mark_evidence_order
from review_m2_training_queues import ap, boundary_ties, pair_history_counts, paired_summary, sampler_factorials, standard_fold_repeats
from typed_evidence import EvidenceIndex, Query


class ObjectiveChecks(unittest.TestCase):
    def test_mark_agreement_compares_only_opposite_evidence_in_the_same_stratum(self):
        weights = np.array([1.2, .8, 1.2, .8, 1., 1.3, .6])
        margins = np.array([1., 0., 5., 5., 100., -100., np.nan])
        groups = np.array([0, 0, 1, 1, 2, 3, 3])
        result = mark_evidence_order(margins, weights, groups)
        self.assertEqual(result, dict(nonunit_events=5, matched_events=4, matched_strata=2,
                                      comparisons=2, ordering=.75))

    def test_precision_in_empty_or_single_class_history_groups(self):
        self.assertIsNone(ap(np.empty(0), np.empty(0, dtype=bool)))
        self.assertIsNone(ap(np.zeros(3), np.zeros(3, dtype=bool)))
        self.assertEqual(ap(np.zeros(3), np.ones(3, dtype=bool)), 1.)
        self.assertEqual(ap(np.zeros(4), np.array([True, False, False, False])), .25)

    def test_r_on_without_eligible_donors_keeps_its_matched_reference(self):
        def cell(on, cases):
            return dict(r_on=on, cross=0, auroc=.5, by_relation={},
                        overall=dict(detected_cases=cases, case_recall=len(cases), event_hits=len(cases),
                                     average_precision=.1))
        results = {"ordinary": cell(False, ["case"]), "standard-r": cell(True, []),
                   "r-rank": cell(True, [])}
        grouped = paired_summary({"plan42/seed42/august": results, "plan42/seed42/march": results})
        delta = grouped["plan42"]["r-rank"]
        self.assertEqual(delta["folds"]["august"]["case_change"], [0])
        self.assertEqual(set(delta["folds"]), {"august"})
        self.assertEqual(set(grouped["plan42/march"]["r-rank"]["folds"]), {"march"})

    def test_review_support_respects_direction_relation_and_tied_arrivals(self):
        frame = pd.DataFrame({"relation": ["a", "b", "a", "a", "a", "a"],
                              "user": ["u", "u", "v", "u", "u", "u"],
                              "pc": ["v", "v", "u", "v", "v", "v"], "timestamp": [1, 2, 3, 4, 4, 5]})
        np.testing.assert_array_equal(pair_history_counts(frame, 3), [1, 1, 3])
        np.testing.assert_array_equal(pair_history_counts(frame.iloc[:5], 3), [1, 1])

    def test_primary_repeats_use_complete_matched_standard_weeks(self):
        def result(value):
            return dict(overall=dict(case_recall=value, event_hits=int(value * 8), detected_cases=["same"] if value else [],
                                     average_precision=value), auroc=value)
        folds = {week: [("seed42", result(value), result(.5))]
                 for week, value in [("august", .75), ("october", .5), ("december", 0.), ("march", 1.)]}
        folds["august"].append(("seed44", result(1), result(0)))
        output = standard_fold_repeats(folds)
        self.assertEqual(list(output), ["seed42"])
        effect = output["seed42"]
        self.assertAlmostEqual(effect["case_recall_change"], -.25 / 3)
        self.assertEqual(effect["event_hits_change"], -2)
        self.assertEqual(effect["distinct_cases"], dict(candidate=1, reference=1, gained=0, lost=0))
        self.assertEqual(effect["leave_one_week_out_case_recall_change"]["december"], .125)

    @staticmethod
    def network():
        x = tgn.Examples(torch.ones(4, 1), (torch.ones(4, 1), torch.ones(4, 1)), np.zeros((4, 2), int))
        return ObjectiveTGN(x, 2, OBJECTIVES["r-interaction"], first=2)

    def test_common_shift_and_gradient_scale(self):
        p, n = torch.tensor([0.], requires_grad=True), torch.tensor([0.], requires_grad=True)
        ref = tgn.penalty([(p, n)])[0]
        result = tgn.penalty([centered_pair(p, n)])[0]
        torch.testing.assert_close(result, ref)
        self.assertEqual(torch.autograd.grad(result, (p, n)), torch.autograd.grad(ref, (p, n)))
        torch.testing.assert_close(centered_pair(p+7, n+7), centered_pair(p, n))

    def test_additive_donor_shortcut_cancels(self):
        m = self.network()
        m.readout = torch.nn.Linear(m.readout[0].in_features, 1)
        torch.manual_seed(42)
        focal = torch.tensor([[.2], [.7]])
        blocks = [torch.randn(2, 2*tgn.HIDDEN+1) for _ in range(2)]
        swapped = [blocks[0], blocks[1] + 3]
        a, b = m.r_training_pair(focal, swapped, 1, blocks[1], m.compatibility(focal, blocks))
        torch.testing.assert_close(a-b, torch.zeros(2), atol=1e-5, rtol=0)
        self.assertGreater(float((m.compatibility(focal, blocks)-m.compatibility(focal, swapped)).detach().abs().max()), .01)

    def test_supported_interaction_survives(self):
        m = self.network()
        class Product(torch.nn.Module):
            def forward(self, x):
                return (x[:, 1] * x[:, 2 + 2*tgn.HIDDEN]).unsqueeze(1)
        m.readout = Product()
        focal = torch.zeros(2, 1)
        blocks = [torch.zeros(2, 2*tgn.HIDDEN+1) for _ in range(2)]
        blocks[0][:, 0] = torch.tensor([1., -1.])
        blocks[1][:, 0] = 1.
        swapped = [blocks[0], -blocks[1]]
        a, b = m.r_training_pair(focal, swapped, 1, blocks[1], m.compatibility(focal, blocks))
        torch.testing.assert_close(a-b, torch.tensor([2., -2.]))

    def test_confidence_uses_strictly_earlier_rows_and_falls_back(self):
        actions = (("a", "use"), ("b", "visit"))
        def measure(extra):
            # On pair u-v, earlier event marks always equal 1 and predecessor lags vary.
            logs = {}
            for name, act in actions:
                times = (list(range(10, 131, 10)) if name == "a" else
                         [7, 18, 25, 36, 47, 58, 65, 76, 87, 98, 105, 116, 129])
                rows = [(t, "u", "v", 1) for t in times]
                rows += [(t, "u", "w", 0) for t in (3, 4)]
                if extra:
                    rows += [(t, "u", "v", 0) for t in (140, 140, 141)]
                logs[name] = pd.DataFrame(sorted(rows), columns=("time", "user", "pc", "mark")).assign(
                    activity=act, id=lambda f: [f"{name}-{i}" for i in range(len(f))])
            idx = EvidenceIndex(logs, actions)
            e = tgn.observed_edges(idx, actions, 200)
            pipe = TypedPreprocessing(idx, e, Settings(0, (1, 5, 15, 140), calendar=False),
                                      [Mark("mark", "a", idx.logs["a"].mark.to_numpy(), (0, 1))])
            q = idx.query(idx.logs["a"].iloc[[2, 0]])
            q = Query(np.array([140, 2]), q.user, q.computer)
            donor = Query(q.time, q.user, q.computer[::-1])
            source = np.zeros(2, dtype=int)
            def mark(real, alt):
                return mark_confidence(pipe, q, source, {"mark": np.full(2, real)}, {"mark": np.full(2, alt)},
                                       np.full(2, True))[0]
            timing, support = timing_confidence(pipe, q, donor, source, np.ones(2, dtype=int))
            return mark(1, 0), mark(0, 1), timing, support
        before = measure(False)
        for a, b in zip(before, measure(True), strict=True):
            np.testing.assert_array_equal(a, b)
        strong, weak, timing, support = before
        self.assertGreater(strong[0], 1)
        self.assertLess(weak[0], 1)
        np.testing.assert_allclose(strong+weak, 2)
        self.assertTrue(support[0])
        self.assertEqual((float(strong[1]), float(timing[1]), bool(support[1])), (1., 1., False))

    def test_no_warmup_uses_original_r_comparison(self):
        examples = tgn.Examples(torch.ones(2, 1), (torch.ones(2, 1), torch.ones(2, 1)), np.zeros((2, 2), int))
        model = ObjectiveTGN(examples, 2, OBJECTIVES["anchored-r-interaction"], 0)
        blocks = [torch.ones(2, 2*tgn.HIDDEN+1) for _ in range(2)]
        positive = torch.tensor([1., -1.])
        result = model.r_training_pair(examples.clock_marks, blocks, 0, blocks[0], positive)
        torch.testing.assert_close(anchored_penalty([result]), tgn.penalty([result[:2]]), atol=0, rtol=0)

    def test_separate_warmup_means_match_an_inline_prefix(self):
        examples = tgn.Examples(torch.ones(3, 1), (torch.arange(6.).view(3, 2),), np.zeros((3, 2), int))
        cfg = OBJECTIVES["anchored-r-interaction"]
        original = ObjectiveTGN(examples, 2, cfg, 2)
        means = tuple(x[:2].mean(dim=0) for x in examples.histories)
        external = ObjectiveTGN(examples, 2, cfg, 0, warmup_means=means)
        torch.testing.assert_close(original.references, external.references, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            ObjectiveTGN(examples, 2, cfg, 2, warmup_means=means)

    def test_unsupported_confidence_reproduces_a_full_optimizer_step(self):
        time = np.array([10,10,20,30,40,50], dtype=np.int64)
        relation = np.array([0,1,0,1,0,1])
        source, target = np.array([0,1,1,0,0,1]), np.array([2,3,2,3,2,2])
        events = time, relation, relation, source, target, np.arange(6)
        torch.manual_seed(17)
        genuine = tgn.Examples(torch.randn(6,2), (torch.randn(6,3),torch.randn(6,3)), np.column_stack((source,target)))
        alt = tgn.Examples(genuine.clock_marks.roll(1,0), genuine.histories, np.column_stack((1-source,target)))
        plan = tgn.TrainingPlan(alt, np.ones(6,bool), np.column_stack((1-source,5-target)),1-relation,
                                tuple(x.flip([0]) for x in genuine.histories),{})
        shape = (4,2,tgn.HIDDEN)
        block = tgn.make_block(events,4,2,2,np.full(8,-1,dtype=np.int64),0,plan)
        flat = {"ordinary":torch.ones(6), "cross":torch.ones(6), "relation":torch.from_numpy(relation)}
        def step(name):
            torch.manual_seed(18)
            cfg = OBJECTIVES[name]
            model = ObjectiveTGN(genuine,2,cfg,0,flat)
            optim = torch.optim.Adam(model.parameters(), lr=.003)
            update, _, ordinary, cross = model.process(block,torch.zeros(shape),genuine,0,plan,.5)
            weighted = within_relation_penalty if cfg.preserve_relation_mass else weighted_penalty
            l1 = (weighted if cfg.confidence == "ordinary" else tgn.penalty)(ordinary)[0]
            l2 = (weighted_penalty if cfg.confidence == "cross" else tgn.penalty)(cross)[0]
            loss = l1+.5*l2
            loss.backward()
            optim.step()
            return [loss.detach(), update.detach(), *model.state_dict().values()]
        expected = step("standard-r")
        for name in ("mark-confidence-r","lag-confidence-r","balanced-mark-r"):
            for a,b in zip(expected,step(name),strict=True):
                torch.testing.assert_close(a,b,rtol=0,atol=0)
        for a, b in zip(step("r-rank"), step("weighted-mark-paired-r"), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_joint_signature_observes_dependence_and_retains_fallback(self):
        acts = (("a","use"),)
        log = frame("a",[(i+1,"u","p","use") for i in range(30)])
        index = EvidenceIndex({"a":log},acts)
        events = tgn.observed_edges(index,acts,40)
        # Both marginal fields are balanced before t=21, but the two never disagreed.
        vals = np.arange(30)%2
        marks = tuple(Mark(n,"a",vals,(0,1)) for n in ("a1","a2"))
        pre = TypedPreprocessing(index,events,Settings(0,calendar=False),marks)
        q = Query(np.array([21,1,21]),np.zeros(3,int),np.zeros(3,int))
        rel, ok = np.zeros(3,int),np.ones(3,bool)
        actual = {"a1":np.ones(3), "a2":np.array([1.,1.,np.nan])}
        altered = {"a1":np.zeros(3), "a2":np.ones(3)}
        base = mark_confidence(pre,q,rel,actual,altered,ok)[0]
        np.testing.assert_array_equal(base,np.ones(3))
        w,audit = joint_mark_confidence(pre,q,rel,actual,altered,ok,base)
        self.assertGreater(w[0],1.)
        self.assertEqual(w[1:].tolist(),[1.,1.])
        self.assertEqual(audit["a"]["supported"],1)
        q_mirror = TypedPreprocessing(index,events,Settings(0,calendar=False),marks[:1])
        np.testing.assert_array_equal(joint_mark_confidence(q_mirror,q,rel,actual,altered,ok,base)[0],base)

    def test_reversal_keeps_weight_support_and_shared_cache(self):
        x = tgn.Examples(torch.ones(4,1), (torch.ones(4,1),), np.zeros((4,2),int))
        w = torch.tensor([.5, 1., 1.125, 1.5])
        cache = {"ordinary":w, "cross":w}
        m = ObjectiveTGN(x, 2, OBJECTIVES["reverse-mark-r"], 0, cache)
        torch.testing.assert_close(m.confidence["ordinary"], torch.tensor([1.5,1.,.875,.5]))
        self.assertIs(m.confidence["cross"], cache["cross"])
        torch.testing.assert_close(cache["ordinary"], torch.tensor([.5,1.,1.125,1.5]))

    def test_sampler_factorial_keeps_opposite_read_dependencies(self):
        ep = np.array([[1,2],[2,4]])
        def plan(offset):
            ordinary = tgn.Examples(torch.full((2,1), float(offset)), (), ep+offset)
            return tgn.TrainingPlan(ordinary,np.ones(2,bool),ep+10*offset,np.ones(2,int),(),{})
        a, b = plan(0), plan(1)
        events = np.array([1,2]), np.array([0,1]), np.array([0,1]), ep[:,0], ep[:,1], np.arange(2)
        schedules = []
        for component in ("standard","ordinary","r","joint"):
            use, opposite = sampler_components(a,b,component)
            ordinary, donor = (b if component in ("ordinary","joint") else a,
                               b if component in ("r","joint") else a)
            self.assertIs(use.ordinary,ordinary.ordinary)
            self.assertIs(use.r_endpoints,donor.r_endpoints)
            self.assertIs(opposite.ordinary,a.ordinary if ordinary is b else b.ordinary)
            self.assertIs(opposite.r_endpoints,a.r_endpoints if donor is b else b.r_endpoints)
            schedules.append(tgn.tape(events,(0,0,2),16,2,2,0,use,
                alternate_r_endpoints=opposite.r_endpoints,alternate_ordinary_endpoints=opposite.ordinary.endpoints))
        for schedule in schedules[1:]:
            assert_matched_tapes(schedules[0],schedule,compare_ordinary=False)

    def test_factorial_report_requires_the_same_examples_in_fixed_families(self):
        columns = {}
        for name,value in (("standard",1),("ordinary",2),("r",3),("joint",6)):
            arm = dict(sampler_wave_sha256="wave", initialization="init", targets=20, ordinary=20,
                       cross=10, steps=1, epochs=10, auroc=value/10,
                       sampler_ordinary_sha256="g" if name in ("ordinary","joint") else "s",
                       sampler_r_sha256="g" if name in ("r","joint") else "s",
                       overall=dict(case_hits=value,event_hits=value,average_precision=value/10))
            columns["plan42/seed42/december/sampler-abc-"+name] = {"standard-r":arm}
        result = next(iter(sampler_factorials(columns).values()))["event_hits"]
        self.assertEqual((result["ordinary_with_standard_r"],result["r_with_standard_ordinary"],
                          result["additive_interaction"]),(1,2,2))
        columns["plan42/seed42/december/sampler-abc-joint"]["standard-r"]["sampler_r_sha256"] = "unexpected"
        with self.assertRaises(ValueError):
            sampler_factorials(columns)

    def test_unit_confidence_preserves_binary_penalty(self):
        p, n = torch.tensor([.5, -1.]), torch.tensor([-.1, 1.4])
        ordinary = tgn.penalty([(p, n)])
        weighted = weighted_penalty([(p, n, torch.ones_like(p))])
        torch.testing.assert_close(ordinary[0], weighted[0])
        self.assertEqual(ordinary[1:], weighted[1:])

    def test_anchored_rank_control_uses_the_same_raw_margin(self):
        m = self.network()
        m.objective = OBJECTIVES["anchored-r-rank"]
        block = [torch.ones(3,2*tgn.HIDDEN+1) for _ in range(2)]
        focal = torch.ones(3,1)
        p = torch.tensor([.1,1.,-2.])
        raw_p,raw_n,a,b = m.r_training_pair(focal,block,1,block[1],p)
        torch.testing.assert_close(raw_p,p)
        torch.testing.assert_close(raw_n,m.compatibility(focal,block))
        torch.testing.assert_close((a,b),centered_pair(raw_p,raw_n))

    def test_anchored_loss_retains_raw_accuracy_and_declared_weights(self):
        raw = torch.tensor([2., -1.]), torch.tensor([0., 1.])
        condition = centered_pair(torch.tensor([2., 3.]), torch.tensor([0., 1.]))
        loss, n, wins = anchored_penalty([(*raw, *condition)])
        expected = .75*tgn.penalty([raw])[0] + .25*tgn.penalty([condition])[0]
        torch.testing.assert_close(loss, expected)
        self.assertEqual((n, wins), (2, 1))

    def test_within_relation_normalization_preserves_unit_rows_and_singletons(self):
        p = torch.tensor([.3, .7, -.4, -1., .1], requires_grad=True)
        n = torch.tensor([.1, .2, 1.4, -.5, 0.], requires_grad=True)
        w = torch.tensor([.5, 1.25, 1., .6, 1.])
        rel = torch.tensor([3, 3, 3, 0, 0])
        pairs = [(v[:2] for v in (p, n, w, rel)), (v[2:] for v in (p, n, w, rel))]
        loss, rows, wins = within_relation_penalty(pairs)
        expected = weighted_penalty([(p, n, torch.tensor([4/7, 10/7, 1., 1., 1.]))])[0]
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(torch.autograd.grad(loss, (p, n)), torch.autograd.grad(expected, (p, n)))
        self.assertEqual((rows, wins), (5, 3))
        self.assertEqual(within_relation_penalty([]), (None, 0, 0))
        fallback = within_relation_penalty([(p, n, torch.ones_like(w), rel)])
        torch.testing.assert_close(fallback[0], tgn.penalty([(p, n)])[0])

    def test_proposal_balancing_ignores_same_time_and_future(self):
        a = np.array([[0]]*11 + [[1]])
        b = 1-a
        times = np.array([1]*10 + [2, 3])
        draws = np.full(12, .75)
        result = balance_directions(a, b, times, draws)
        np.testing.assert_array_equal(result, [True]*10 + [False, True])
        np.testing.assert_array_equal(result[:10], balance_directions(a[:10], b[:10], times[:10], draws[:10]))

    def test_clock_foil_preserves_other_fields_and_prefix(self):
        # Three eight-hourly arrivals per day with identical observed categorical context.
        times = np.arange(0, 32*72, 8)
        phase = times % 24 * (2*np.pi / 24)
        fields = torch.tensor(np.column_stack((np.sin(phase), np.cos(phase), np.zeros((len(times), 2)),
                                               np.ones(len(times)))), dtype=torch.float32)
        endpoints = np.zeros((len(times), 2), int)
        actual = tgn.Examples(fields, (), endpoints)
        def run(stop):
            fake = fields[:stop].clone()
            fake[:, 4] = 0
            plan = tgn.TrainingPlan(tgn.Examples(fake, (), endpoints[:stop]), np.ones(stop, bool),
                                    endpoints[:stop], np.full(stop, -1), (), {})
            model, audit = previous_clock_plan(actual, plan, times, np.zeros(len(times), int), 0, stop, ("a",), 24)
            self.assertIs(model.ordinary.endpoints, plan.ordinary.endpoints)
            self.assertIs(model.r_endpoints, plan.r_endpoints)
            return model.ordinary.clock_marks, audit
        full, audit = run(len(times))
        clipped, _ = run(len(times)//2)
        torch.testing.assert_close(full[:len(clipped)], clipped, rtol=0, atol=0)
        changed = full[:, 4] == 1
        self.assertGreater(audit["accepted"], 10)
        self.assertFalse(changed[times < 24].any())
        torch.testing.assert_close(full[changed, 2:], fields[changed, 2:])
        for i in np.flatnonzero(changed):
            earlier = (times >= times[i]-7*24) & (times <= times[i]-24)
            self.assertTrue(torch.any(torch.all(fields[earlier, :2] == full[i, :2], dim=1)))
            self.assertFalse(torch.equal(full[i, :2], fields[i, :2]))

    def test_daily_phase_preference_is_not_identifiable_from_shifted_tgn_histories(self):
        def stream(shift):
            logs = {}
            for name, action, offset in (("file","File Open",0),("logon","Logon",-300),("device","Connect",-120)):
                rows = [(day*DAY+(9+shift)*HOUR+offset,"A","X",action) for day in range(9)]
                logs[name] = frame(name,rows)
            index = EvidenceIndex(logs,ACTIONS)
            events = tgn.observed_edges(index,ACTIONS,9*DAY)
            events = (*events[:-1],np.arange(len(events[0])))
            query = Query(events[0],events[3],events[4]-index.users)
            genuine = study.examples(index,query,study.focal_fields(index,events))
            torch.manual_seed(19)
            net = tgn.RelationTGN(genuine,len(ACTIONS))
            shape = index.users+index.hosts,len(index.names),tgn.HIDDEN
            state = torch.zeros(shape)
            cutoff = len(query.time)-1
            self.assertEqual(index.names[events[1][cutoff]],"file")
            history = (*events[:-1],np.full(len(query.time),-1))
            prefix, = tgn.tape(history,(0,cutoff),*shape[:2],len(ACTIONS),0,None)
            tgn.replay_path(net,state,prefix)
            typed = [torch.cat((state[genuine.endpoints[cutoff],r].reshape(1,-1),h[[cutoff]]),1)
                     for r,h in enumerate(genuine.histories)]
            pre = TypedPreprocessing(index,events,Settings(int(query.time[0])),())
            q = query.take([cutoff])
            base = pre.keys(q)[2]*24
            hours = pre.layers["file"].hours[2]
            counts = [int(hours.before(base+h,q.time,hours.first(base+h))[0]) for h in (9,13)]
            return net,typed,genuine.clock_marks[[cutoff]],counts
        model, early, nine, counts_a = stream(0)
        _, late, thirteen, counts_b = stream(4)
        self.assertEqual((counts_a,counts_b),([8,0],[0,8]))
        for a,b in zip(early,late,strict=True):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertFalse(torch.equal(nine,thirteen))
        # Opposite preferred clock requires opposite local histories. The frozen-head input pair
        # (nine, thirteen) is identical in the two streams, for any fixed readout weights.
        for phase in (nine,thirteen):
            torch.testing.assert_close(model.compatibility(phase,early),model.compatibility(phase,late),rtol=0,atol=0)

    def test_exact_queue_boundary_with_tied_case_events(self):
        # One slot for three tied rows. Either case can occupy it, neither is certain.
        scores = np.r_[np.arange(60,11,-1), 10,10,10, 1]
        labels = np.zeros(len(scores),bool)
        labels[[49,50,51]] = True
        ids = {49:{"a"},50:{"a"},51:{"b"}}
        ordered = pd.DataFrame({"day":np.zeros(len(scores),int)})
        result = boundary_ties(ordered,scores,labels,ids)
        self.assertEqual((result["minimum_event_hits"],result["maximum_event_hits"]), (1,1))
        self.assertEqual((result["guaranteed_cases"],result["individually_possible_cases"]), (0,2))
        # Two slots now remain. A case with two of the three tied rows is certain to be reached.
        scores[48] = 10
        scores[51] = 1
        labels[48] = True
        ids[48] = {"b"}
        result = boundary_ties(ordered,scores,labels,ids)
        self.assertEqual((result["guaranteed_cases"],result["individually_possible_cases"]), (1,2))

    def test_relation_contrast_retains_typed_pair_and_clock(self):
        time = np.array([1, 2, 3, 3, 4, 5, 6])
        rel = np.array([0, 0, 1, 1, 1, 0, 1])
        marks = np.column_stack((time, np.eye(2)[rel]))
        ep = np.column_stack((np.zeros(7, int), np.ones(7, int)))
        actual = tgn.Examples(torch.tensor(marks), (), ep)
        alt = tgn.Examples(torch.tensor(marks[2:].copy()), (), ep[2:].copy())
        alt.clock_marks[:, 1:] += 2  # A visibly different placeholder for the original same-relation foil.
        plan = tgn.TrainingPlan(alt, np.ones(5, bool), ep[2:].copy(), np.full(5,-1), (), {})
        new, audit = previous_relation_plan(actual, plan, time, rel, 2, 7, ("a","b"), 1, fraction=1)
        self.assertGreaterEqual(audit["accepted"], 2)
        for row in (0, 1):  # Neither tied event can donate a same-time mark.
            torch.testing.assert_close(new.ordinary.clock_marks[row, 1:], actual.clock_marks[0, 1:])
        torch.testing.assert_close(new.ordinary.clock_marks[:, 0], actual.clock_marks[2:, 0])
        self.assertIs(new.ordinary.endpoints, plan.ordinary.endpoints)
        self.assertIs(new.r_endpoints, plan.r_endpoints)
        short, _ = previous_relation_plan(actual, tgn.TrainingPlan(
            tgn.Examples(alt.clock_marks[:3], (), ep[2:5]), np.ones(3,bool), ep[2:5], np.full(3,-1), (), {}),
            time, rel, 2, 5, ("a","b"), 1, fraction=1)
        torch.testing.assert_close(short.ordinary.clock_marks, new.ordinary.clock_marks[:3])


if __name__ == "__main__":
    unittest.main()
