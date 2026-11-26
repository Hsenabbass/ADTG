# `src/eval` — Triage Evaluation Engine, Moving-Block Bootstrap & Provenance Runner

Daily selections and applicable bootstrap comparisons follow deterministic `(-score, event_idx)` ordering. Expected random-tie metrics are supporting checks under `expected_random_ties`. AP/AUROC keep equal scores tied. Supply **exactly the target split's annotations** and complete prediction tables with status/reason columns; incomplete inputs are rejected.

The [4.3 report](../../docs/baselines/04-3-Evaluation-and-Provenance.md) records verification and resource definitions. RAM peaks are sampled RSS (10 ms; shorter spikes may be missed); unavailable RSS is null. Classical fit time includes internal preprocessing/replay, not pure optimization. CUDA peaks reset per stage. Final summary-refresh writing is explicitly excluded. Optional score-component summaries were removed.

Use `python -m src.eval.experiments --prepared-root "<prepared>" --output-root "<new runs root>"` for the manifest-backed M4 development plan. See [04.4](../../docs/baselines/04-4-Integration-and-Runs.md) for fixed settings, complete replay/failure handling and reproduction. M6 owns final held-out comparisons. Bare synthetic examples below omit the production manifest and are labelled `manifest_verified=False`.

Use `python -m src.eval.study --help` for manifest-backed M6 development studies. The [6.1 record](../../docs/evaluation/06-1-Comparison-Readiness.md#first-implementation-and-exit-checks) links the fixed full-validation preflight plan and explains artifacts, budgets and restart behavior.

For 6.2 development, pass the [April](../../verification/issue38_reference_april_plan.json), [July](../../verification/issue38_reference_july_plan.json) and [October](../../verification/issue38_reference_october_plan.json) plans separately via `--plan`, using a distinct `--output-root` for each. Each fits 100,000 observations and scores the following complete timestamp groups. The July plan runs EdgeBank alone because the July R-on outputs already exist. The [6.2 comparison record](../../docs/evaluation/06-2-Validation-Tuning-and-Selection.md#first-comparison-and-budget) specifies their reuse and the across-period comparison. Use `split: canonical` or omit the field for full-scale training and validation.

Use `python -m src.eval.one_hop_runs --help` for local training of the proposed model and frozen validation predictions. The [5.3 record](../../docs/models/05-3-Reference-Training-and-Checkpoints.md) describes settings, artifacts and checks.

---

## Quick Reference

### 1. End-to-End Detector Evaluation with Resource & Provenance Logging

```python
from src.eval import run_detector_evaluation
from src.models import IsolationForestDetector
from tests.fixtures.synthetic_stream import generate_synthetic_stream

bundle = generate_synthetic_stream(num_events=800, seed=2026)
detector = IsolationForestDetector(n_estimators=100, seed=42)

pred_df, eval_dict, tracker = run_detector_evaluation(
    detector,
    train_df=bundle.train,
    target_df=bundle.val,
    annotations_df=bundle.annotations[bundle.annotations.event_idx.isin(bundle.val.event_idx)],
    warmup_df=bundle.warmup,
    model_name="iforest",
    split="val",
    seed=42,
    batch_size=500,
    train_applicable=True,
    output_dir="outputs/eval",
    config={"n_estimators": 100},
)

print("Pooled AP:", eval_dict["metrics"]["ap_overall"])
print("Macro Precision@50 (all days):", eval_dict["metrics"]["macro_precision_at_k_all_days"])
print("Scenario Recall@50:", eval_dict["metrics"]["scenario_recall_at_k"])
print("Inference ms / 1k events:", eval_dict["resources"]["infer_ms_per_1k"])
```

### 2. Standalone Prediction Artifact Evaluation

```python
from src.eval import evaluate_predictions, save_evaluation_json

eval_dict = evaluate_predictions(
    predictions_df=pred_df,
    annotations_df=bundle.annotations[bundle.annotations.event_idx.isin(bundle.val.event_idx)],
    events_df=bundle.val,
    model_name="iforest",
    split="val",
    seed=42,
    strict=True,
    output_json_path="outputs/eval/evaluation_iforest_val_seed42.json",
)
```

### 3. Multi-Seed Summary & Paired Moving-Block Bootstrap (7d Primary, 1d/14d Sensitivity)

```python
from src.eval import run_bootstrap_with_sensitivity, summarize_multi_seed_runs

# Summarize 3 seeds (individual runs, mean, and sample std with ddof=1)
seed_summary = summarize_multi_seed_runs({42: eval_s42, 43: eval_s43, 44: eval_s44})

# Paired 2,000-replicate moving-block bootstrap across aligned seeds
bootstrap_results = run_bootstrap_with_sensitivity(
    predictions_model_a={42: preds_a_42, 43: preds_a_43, 44: preds_a_44},
    predictions_model_b={42: preds_b_42, 43: preds_b_43, 44: preds_b_44},
    annotations_df=bundle.annotations[bundle.annotations.event_idx.isin(bundle.val.event_idx)],
    events_df=bundle.val,
    n_replicates=2000,
    primary_block_days=7,
    sensitivity_block_days=(1, 14),
    seed=42,
    budget_k=50,
    model_a_name="proposed_ctdg",
    model_b_name="ref_ctdg",
)
```

### 4. Running the Verification Suite

```powershell
python -m pytest tests/test_evaluator_synthetic.py -v
```
