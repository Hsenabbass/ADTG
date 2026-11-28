from itertools import permutations

import numpy as np
import pandas as pd
from scipy.stats import betabinom

from tools.overnight_change import change_evidence
from tools.overnight_diagnose import best_prefixes
from tools.overnight_relation_forecast import Postings, previous_counts, proportions, upper_surprise
from tools.overnight_score_history import percentiles
from src.models.relation_forecast import RelationMix
from src.models.relation_forecast import joint_forecast_score
from src.models.relation_change import uncertainty_of_increase


def test_hindsight_bound_matches_exhaustive_feasible_orders():
    days = pd.DataFrame({"relation_id": [0, 0, 1, 2, 2], "rank": [1, 3, 2, 4, 5],
                         "label": [0, 1, 0, 1, 1]})
    feasible = [order for order in permutations(range(5)) if order.index(0)<order.index(1)
                and order.index(3)<order.index(4)]
    for k in range(1, 6):
        expected = max(int(days.label.iloc[list(order[:k])].sum()) for order in feasible)
        assert best_prefixes(days, k) == expected


def test_calendar_percentiles_cold_start_and_no_current_day_feedback():
    data = pd.DataFrame({"position": list(range(5)), "day": [1, 1, 2, 2, 2],
                         "src_id": [0]*5, "dst_id": [0]*5, "relation_id": [0]*5,
                         "score": [.2, .4, .35, .1, .35]})
    values = percentiles(data)
    np.testing.assert_allclose(values[:2], [[.2]*3, [.4]*3])
    np.testing.assert_allclose(values[2], values[4])
    np.testing.assert_allclose(values[2,0], (1+.35)/3)
    assert np.all(values[3] < values[4])


def test_known_mark_upper_tail_and_grouped_change():
    q, kappa = .2, 8.
    values = upper_surprise(np.array([q]*3), kappa, np.array([0,2,3]), np.array([3,3,3]))
    true = [-np.log(sum(betabinom.pmf(np.arange(k,4), 3, kappa*q+1, kappa*(1-q)))) for k in (0,2,3)]
    np.testing.assert_allclose(values, true, atol=1e-12)
    assert change_evidence([], (1, 5, .01), 16) == 0
    assert change_evidence([(1, 5, .01)], (1, 5, .01), 16) == 0
    assert change_evidence([(1, 5, .01)], (2, 5, .01), 16) > 0


def test_dyad_backoff_excludes_the_same_edge_from_both_endpoints():
    now = pd.Timestamp("2010-06-01")
    past = now - pd.Timedelta(days=40)
    history = pd.DataFrame({"src_id": [1,1,3,1], "dst_id": [2,4,2,2], "relation_id": [0,1,1,1],
                            "timestamp": [past,past,past,now]})
    index = Postings(history, [0,1])
    query = history.iloc[[-1]]
    old = previous_counts(index, query, ("src_id","dst_id"))
    np.testing.assert_array_equal(old[0], [[1,0,0]])
    np.testing.assert_array_equal(old[1], [[0,1,0]])
    np.testing.assert_array_equal(old[2], [[0,1,0]])
    prediction = proportions(np.array([0.,0.,0.,0.]), old, np.array([.4,.4,.2]))
    np.testing.assert_allclose(prediction, [[.6,.35,.05]])


def test_forecaster_supports_new_types_and_renamed_nodes_without_future_feedback():
    t = pd.Timestamp("2012-02-01")
    history = pd.DataFrame({"timestamp": [t-pd.Timedelta(days=40),t-pd.Timedelta(days=39),t,t],
                            "src_id":[3,4,3,3], "dst_id":[8,8,8,9], "relation_id":["a","b","new","c"]})
    model = RelationMix("pair", ("a","b","c"), (.4,.35,.2,.05), (1.,2.,1.,0.))
    target = history.iloc[-2:]
    score = model.statistics(Postings(history,model.vocabulary), target)
    future = history.iloc[[0]].assign(timestamp=t+pd.Timedelta(days=1),relation_id="new")
    expanded = pd.concat([history,future],ignore_index=True)
    saved = RelationMix.restore(model.checkpoint())
    pd.testing.assert_frame_equal(score,saved.statistics(Postings(expanded,model.vocabulary),target))
    renamed = history.assign(src_id=history.src_id+99,dst_id=history.dst_id*2)
    pd.testing.assert_frame_equal(score,model.statistics(Postings(renamed,model.vocabulary),renamed.iloc[-2:]))
    assert np.isfinite(score.to_numpy()).all()


def test_joint_evidence_preserves_neural_order_when_the_rate_is_ordinary():
    scores = np.array([.15,.16,.65,.9])
    reference = np.array([.1,.3,.6,.8])
    zero = np.zeros(4)
    joint = joint_forecast_score(scores,zero,reference,zero)
    assert np.all(np.diff(joint)>0)
    raised = joint_forecast_score(scores,np.array([10.,0.,0.,0.]),reference,zero)
    assert raised[0]>joint[0]
    np.testing.assert_array_equal(raised[1:],joint[1:])


def test_change_posterior_starts_at_the_mixture_prior_and_only_uses_the_observed_type():
    from scipy.special import betainc

    expected = np.array([[.25,.75], [.25,.75]])
    counts = np.zeros((2,2),dtype=int)
    marks = np.array([0,1])
    uncertainty, prediction = uncertainty_of_increase(counts,expected,marks,4.,0.)
    np.testing.assert_allclose(prediction,[.25,.75])
    q = prediction
    np.testing.assert_allclose(uncertainty,.5+.5*betainc(4*q+1,4*(1-q),q))
    uncertain, _ = uncertainty_of_increase(np.array([[10,0]]),expected[:1],marks[:1],4.,0.)
    assert uncertain[0]<uncertainty[0]


def test_public_combination_rejects_another_rate_checkpoint(tmp_path):
    import json
    import pytest
    from src.data.pipeline import sha256
    from src.models.base import format_predictions_table
    from tools.apply_joint_forecast import apply

    paths = []
    for model, digest, values in (("one_hop","neural-state",[.2,.6]),
                                  ("relation_forecast","count-state",[0.,4.])):
        folder = tmp_path/model
        folder.mkdir()
        path = folder/"predictions.parquet"
        format_predictions_table([1,2],values).to_parquet(path,index=False)
        (folder/"request.json").write_text(json.dumps(dict(
            model=model,settings={"scope":"pair"},partitions={"train":{"membership_sha256":"train"}})))
        (folder/"result.json").write_text(json.dumps(dict(
            status="complete",checkpoint_sha256=digest,artifacts={path.name:sha256(path)})))
        paths.append(path)
    calibration = tmp_path/"reference.npz"
    dest = tmp_path/"combined.parquet"
    reference = dict(neural=np.array([.2,.5]),change=np.array([1.,2.]),
                     checkpoint="neural-state",fit_sha="train")
    np.savez(calibration,**reference,forecast_checkpoint="different-state")
    with pytest.raises(ValueError,match="different forecast checkpoint"):
        apply(*paths,calibration,dest)
    assert not dest.exists()
    np.savez(calibration,**reference,forecast_checkpoint="count-state")
    apply(*paths,calibration,dest)
    np.testing.assert_array_equal(pd.read_parquet(dest).score,
                                  joint_forecast_score([.2,.6],[0.,4.],reference["neural"],reference["change"]))
