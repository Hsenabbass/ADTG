"""Model-specific fit and frozen restore for the M6 study runner."""

from dataclasses import asdict
from hashlib import sha256
from time import perf_counter

import joblib
import torch

from src.eval.comparison_readiness import canonicalize_model_config
from src.eval.experiments import SETTINGS
from src.models import EdgeBankDetector, IsolationForestDetector, MidasRDetector
from src.models.one_hop import OneHopConfig, OneHopSampling
from src.models.one_hop_controls import TRAINING_CONTROLS
from src.models.one_hop_training import OneHopDetector, OneHopTraining


class OneHopAdapter:
    deterministic = False
    checkpoint_suffix = ".pt"
    allowed_variants = ("r_on", "r_off", *TRAINING_CONTROLS[1:])

    def normalize(self, candidate):
        variant = candidate["variant"]
        if variant not in self.allowed_variants:
            raise ValueError("Choose a registered one-hop variant")
        settings = candidate["settings"]
        if set(settings) - {"training", "history", "sampling"}:
            raise ValueError("Unknown one-hop settings")
        training = dict(settings.get("training", {}))
        weight = training.setdefault("cross_weight", 0.0 if variant == "r_off" else 0.5)
        if (weight == 0) != (variant == "r_off"):
            raise ValueError("Only R-off uses zero R weight")
        history = dict(settings.get("history", {}))
        for name in ("relations", "views"):
            if name in history:
                history[name] = tuple(history[name])
        sampling = settings.get("sampling", {})
        if "seed" in sampling:
            raise ValueError("Declare seeds on the candidate, outside its settings")
        training_config = OneHopTraining(**training)
        if not all(1 <= step <= training_config.epochs for step in candidate["checkpoints"]):
            raise ValueError("Declare checkpoint passes within the scheduled fit")
        result = {
            "training": asdict(training_config),
            "history": asdict(OneHopConfig(**history)),
            "sampling": asdict(OneHopSampling(**sampling)),
        }
        del result["sampling"]["seed"]
        return result

    def fit(self, job, frames, provenance, output, guard):
        cfg = job["settings"]
        history = {**cfg["history"], "relations": tuple(cfg["history"]["relations"]),
                   "views": tuple(cfg["history"]["views"])}
        control = job["variant"] if job["variant"] in TRAINING_CONTROLS else "standard"
        detector = OneHopDetector(
            training=OneHopTraining(**cfg["training"]), history=OneHopConfig(**history),
            sampling=OneHopSampling(seed=job["seed"], **cfg["sampling"]), control=control,
            provenance=provenance, guard=guard.check,
        )
        checkpoints = {}

        def save(step, checkpoint):
            if step in job["checkpoints"]:
                name = f"checkpoint_{step}{self.checkpoint_suffix}"
                torch.save(checkpoint, output / name)
                guard.check_artifacts()
                checkpoints[str(step)] = name

        detector.fit(frames["train"], warmup=frames["warmup"], selection_hook=save)
        return {
            "checkpoints": checkpoints,
            "config": detector.get_config(),
            "index_seconds": detector.index_seconds,
            "initial_weights_sha256": detector.initial_weights_sha256,
            "epochs": detector.epoch_stats,
        }

    def restore(self, job, path, frames, provenance, guard):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["provenance"] != provenance or checkpoint["epoch"] != job["step"]:
            raise ValueError("One-hop checkpoint differs from the requested preparation or pass")
        return OneHopDetector.restore(checkpoint, guard=guard.check, device="cpu")

    def bind(self, detector, job, frames):
        detector.bind_replay(frames["warmup"], frames["train"], frames["val"])
        if job["disruption_seed"] is not None:
            detector.enable_inference_disruption(job["disruption_seed"])

    def fitted_signature(self, detector):
        if detector.model.training or any(weight.requires_grad for weight in detector.model.parameters()):
            raise ValueError("Frozen one-hop parameters must remain in evaluation mode")
        weights = sha256()
        for name, value in detector.model.state_dict().items():
            weights.update(name.encode())
            weights.update(value.detach().cpu().numpy().tobytes())
        return joblib.hash((weights.hexdigest(), detector.get_config(),
                            detector.model.vocabularies, detector.preparation))


class ClassicalAdapter:
    checkpoint_suffix = ".joblib"

    def __init__(self, family, detector_class, *, deterministic=False):
        self.family = family
        self.detector_class = detector_class
        self.deterministic = deterministic

    def normalize(self, candidate):
        if candidate["variant"] != "standard" or candidate["checkpoints"] != [1]:
            raise ValueError("A classical model has one fitted state and the standard variant")
        allowed = {
            "edgebank": {"mode", "window_seconds", "window_span_fraction", "scoring", "key_mode"},
            "midas_r": {"num_rows", "num_buckets", "tick_width_seconds", "decay_factor", "use_log1p"},
            "iforest": {"n_estimators", "max_samples", "contamination", "rolling_windows_seconds",
                        "categorical_encoding", "missing_elapsed_strategy", "use_precomputed_elapsed"},
        }[self.family]
        overrides = candidate["settings"]
        if set(overrides) - allowed:
            raise ValueError("Use declared classical model settings and candidate seeds")
        supplied = {**SETTINGS[self.family], **overrides}
        settings = {k: v for k, v in canonicalize_model_config(self.family, supplied).items()
                    if k in allowed and (k != "window_span_fraction" or v is not None)}
        if self.family == "iforest":
            settings.update(use_precomputed_elapsed=supplied["use_precomputed_elapsed"], n_jobs=1)
        self.detector_class(**settings)
        return settings

    def fit(self, job, frames, provenance, output, guard):
        config = job["settings"]
        if not self.deterministic:
            config = {**config, "seed": job["seed"]}
        detector = self.detector_class(**config)
        started = perf_counter()
        detector.fit(frames["train"], warmup=frames["warmup"])
        fit_seconds = perf_counter() - started
        detector.reset_state()
        name = f"checkpoint_1{self.checkpoint_suffix}"
        joblib.dump(detector, output / name, compress=3)
        guard.check_artifacts()
        return {"checkpoints": {"1": name}, "config": detector.get_config(), "fit_seconds": fit_seconds}

    def restore(self, job, path, frames, provenance, guard):
        # The scheduler verifies the digest of its own locally produced fit.
        detector = joblib.load(path)
        if type(detector) is not self.detector_class:
            raise ValueError("Checkpoint class does not match the declared adapter")
        return detector

    def bind(self, detector, job, frames):
        """Classical replay binds observations through the detector interface."""

    def fitted_signature(self, detector):
        # Reset before hashing, so only configuration and fitted state are compared.
        return joblib.hash(detector)


ADAPTERS = {
    "one_hop": OneHopAdapter(),
    "edgebank": ClassicalAdapter("edgebank", EdgeBankDetector, deterministic=True),
    "midas_r": ClassicalAdapter("midas_r", MidasRDetector),
    "iforest": ClassicalAdapter("iforest", IsolationForestDetector),
}
