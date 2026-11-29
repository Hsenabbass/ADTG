"""Run an explicit, bounded local development study on canonical validation."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256 as digest
import json
from math import isfinite
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl
    import signal

import numpy as np

from src.data.pipeline import membership_sha256, sha256
from src.eval.reference_runs import RunLimits, prepared_provenance
from src.eval.runner import validate_replay
from src.eval.study_adapters import ADAPTERS
from src.eval.study_splits import DEVELOPMENT_WINDOWS, PARTITION_FIELDS, load_study_frames, partition_facts
from src.models.base import format_predictions_table, save_predictions_parquet


MANIFEST = "manifests/split_manifest_v1.json"
PAIR_VARIANTS = {
    ("r_on", "r_off"): False,
    ("same_support_r_on", "same_relation"): True,
    ("shuffle_support_r_on", "shuffled"): True,
}
FIT_FIELDS = ("initial_weights_sha256",)
EPOCH_FIELDS = ("event_plan_sha256", "training_targets_sha256", "optimizer_boundaries_sha256")


def _read(path):
    return json.loads(path.read_text())


def _write(path, value):
    """Commit a whole record, leaving an earlier record intact on interruption."""
    staging = path.with_suffix(".tmp")
    with staging.open("w") as handle:
        json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    staging.replace(path)
    if sys.platform != "win32":
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def _identity(value):
    return digest(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _now():
    return datetime.now(timezone.utc).isoformat()


def _positive_int(value):
    return type(value) is int and value > 0


def _finite_positive(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


def _fields(mapping, required, optional=()):
    if not isinstance(mapping, dict) or set(required) - mapping.keys() or mapping.keys() - set(required) - set(optional):
        raise ValueError(f"Expected required fields {required} and optional fields {optional}")


def normalize_plan(plan):
    _fields(plan, ("dataset", "mode", "threads", "batch_targets", "limits", "study_seconds",
                   "trial_seconds", "max_attempts", "attempts_per_job", "candidates"), ("pairs", "split"))
    if plan["dataset"] not in ("full", "pilot") or plan["mode"] not in ("preflight", "validation"):
        raise ValueError("Choose the full or pilot namespace and preflight or validation mode")
    split = plan.get("split", "canonical")
    if not isinstance(split, str) or (
        split != "canonical" and (split not in DEVELOPMENT_WINDOWS or plan["dataset"] != "full")
    ):
        raise ValueError("Choose a registered development split in the full namespace")
    if not all(_positive_int(plan[k]) for k in ("threads", "batch_targets", "max_attempts", "attempts_per_job")):
        raise ValueError("Thread, batch and attempt allowances must be positive integers")
    for key in ("study_seconds", "trial_seconds"):
        if not _finite_positive(plan[key]):
            raise ValueError("Declare finite positive study and trial budgets")
    limits = plan["limits"]
    _fields(limits, ("seconds", "memory_mib", "new_disk_mib", "free_disk_mib"))
    if not _finite_positive(limits["seconds"]) or not all(
        _positive_int(limits[k]) for k in ("memory_mib", "new_disk_mib", "free_disk_mib")
    ):
        raise ValueError("Declare finite positive worker limits")
    RunLimits(**limits)
    candidates = {}
    for entry in plan["candidates"]:
        _fields(entry, ("name", "model", "variant", "settings", "seeds", "checkpoints"), ("disruption_seed",))
        name = entry["name"]
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", name) or name in candidates:
            raise ValueError("Candidate names must be unique lowercase identifiers")
        if entry["model"] not in ADAPTERS or not isinstance(entry["settings"], dict):
            raise ValueError("Candidate requires a registered adapter and a settings object")
        adapter = ADAPTERS[entry["model"]]
        for key in ("seeds", "checkpoints"):
            values = entry[key]
            if not isinstance(values, list) or not values or any(
                type(v) is not int or not 0 <= v < 2**32 for v in values
            ) or sorted(set(values)) != values:
                raise ValueError(f"{key} must be a sorted nonempty list of unique unsigned integers")
        if adapter.deterministic and len(entry["seeds"]) != 1:
            raise ValueError("A deterministic fit has one seed slot")
        intervention = entry.get("disruption_seed")
        if intervention is not None and (
            type(intervention) is not int or not 0 <= intervention < 2**32
            or (entry["model"], entry["variant"]) != ("one_hop", "r_on")
        ):
            raise ValueError("Only the frozen R-on model supports the declared inference intervention")
        candidates[name] = {**entry, "settings": adapter.normalize(entry), "disruption_seed": intervention}
    if not candidates:
        raise ValueError("Declare at least one candidate")
    pairs = plan.get("pairs", [])
    paired = set()
    for pair in pairs:
        if not isinstance(pair, list) or len(pair) != 2 or any(
            not isinstance(name, str) or name not in candidates or name in paired for name in pair
        ):
            raise ValueError("A matched pair names two declared candidates with no reused arm")
        left, right = (candidates[name] for name in pair)
        variants = left["variant"], right["variant"]
        if variants not in PAIR_VARIANTS or left["model"] != right["model"] or left["model"] not in ("one_hop", "rs_mem_ctdg"):
            raise ValueError("Unknown one-hop matched comparison")
        if any(left[k] != right[k] for k in ("seeds", "checkpoints")):
            raise ValueError("Match seeds and checkpoint opportunities")
        left_settings, right_settings = left["settings"], right["settings"]
        if not PAIR_VARIANTS[variants]:
            right_settings = {**right_settings, "training": {
                **right_settings["training"], "cross_weight": left_settings["training"]["cross_weight"]
            }}
        if left_settings != right_settings:
            raise ValueError("Matched settings differ outside the allowed treatment")
        paired.update(pair)
    # Canonicalize tuples so that an identical plan survives a JSON round trip.
    return json.loads(json.dumps({**plan, "candidates": list(candidates.values()), "pairs": pairs},
                                 allow_nan=False))


@contextmanager
def _lock(output):
    with (output / ".lock").open("a+") as handle:
        if sys.platform == "win32":
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("This study already has an active scheduler or worker") from exc
            try:
                yield None
            finally:
                handle.seek(0)
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
        else:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("This study already has an active scheduler or worker") from exc
            yield handle.fileno()


def _valid_artifacts(location, result):
    artifacts = result["artifacts"]
    return bool(artifacts) and all(
        Path(name).name == name and (location / name).is_file() and sha256(location / name) == expected
        for name, expected in artifacts.items()
    )


def _launch(request, location, lock_descriptor, timeout):
    cwd = Path(__file__).resolve().parents[2]
    threads = str(request["threads"])
    environment = {**os.environ, **{key: threads for key in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"
    )}}
    popen_kwargs = {}
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True
        if lock_descriptor is not None:
            popen_kwargs["pass_fds"] = (lock_descriptor,)
    with (location / "worker.log").open("w") as log:
        with subprocess.Popen(
            [sys.executable, "-B", "-m", "src.eval.study_worker", str(location)],
            cwd=cwd, env=environment, stdout=log, stderr=subprocess.STDOUT,
            **popen_kwargs,
        ) as child:
            try:
                code = child.wait(timeout=timeout)
            except BaseException:
                if sys.platform == "win32":
                    try:
                        subprocess.run(
                            ["taskkill", "/F", "/T", "/PID", str(child.pid)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
                        )
                    except OSError:
                        child.kill()
                else:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                child.wait()
                raise
    return code


def _failure_rows(location, request, reason):
    if request["stage"] != "score" or (location / "predictions.parquet").exists():
        return
    first = request["first_val_id"]
    ids = np.arange(first, first + request["partitions"]["val"]["events"], dtype=np.int64)
    if membership_sha256(ids) != request["partitions"]["val"]["membership_sha256"]:
        return
    scores = np.full(len(ids), np.nan)
    predictions = format_predictions_table(ids, scores, error_reason=[reason] * len(ids))
    staging = location / "failed_predictions.tmp"
    save_predictions_parquet(predictions, staging, expected_event_idx=ids)
    staging.replace(location / "predictions.parquet")


class Study:
    """Own the persistent queue, reservations, and hash-verified results."""

    def __init__(self, prepared, output, plan, lock_descriptor):
        self.output, self.plan, self.lock_descriptor = output, plan, lock_descriptor
        manifest_path = prepared / MANIFEST
        manifest = _read(manifest_path)
        provenance = prepared_provenance(prepared, manifest, plan["dataset"], manifest_path)
        split = plan.get("split", "canonical")
        if split == "canonical":
            partitions = manifest["datasets"][plan["dataset"]]["partitions"]
            facts = {name: {key: partitions[name][key] for key in PARTITION_FIELDS}
                     for name in ("warmup", "train", "val")}
        else:
            frames = load_study_frames(prepared, plan["dataset"], split, include_validation=True)
            if any(frame.attrs["preparation"] != provenance["preparation"] for frame in frames.values()):
                raise ValueError("Preparation changed while registering the fixed split")
            validate_replay(frames["train"], frames["warmup"], frames["val"], (), "val")
            facts = {name: partition_facts(frame) for name, frame in frames.items()}
            provenance["development_split"] = {
                "name": split, "canonical_training_offsets": list(DEVELOPMENT_WINDOWS[split]),
                "partitions": facts,
            }
        if split != "canonical" or (plan["dataset"] == "full" and plan["mode"] == "validation"):
            for candidate in plan["candidates"]:
                if candidate["model"] == "one_hop":
                    settings = candidate["settings"]["training"]
                    if settings["first_target"] != 0 or settings["stop_target"] not in (None, facts["train"]["events"]):
                        raise ValueError("Fit every row of the declared split. Use a fixed development split for smaller validation studies.")
        self.base = {
            "prepared_root": str(prepared), "dataset": plan["dataset"], "mode": plan["mode"],
            "split": split, "provenance": provenance, "partitions": facts, "limits": plan["limits"],
            "first_val_id": facts["warmup"]["events"] + facts["train"]["events"],
            "threads": plan["threads"], "batch_targets": plan["batch_targets"],
        }
        identity = {"schema": 1, "plan": plan, "execution": self.base}
        self.study_id = _identity(identity)
        identity["study_id"] = self.study_id
        metadata = output / "study.json"
        if metadata.exists():
            if _read(metadata) != identity:
                raise ValueError("Study plan, sources, or preparation changed. Use a new output directory.")
        else:
            _write(metadata, identity)
        self.reservations = [
            _read(path) for path in sorted(output.glob("*/attempt-*/reservation.json"))
        ]
        self.jobs = {}

    def run_job(self, spec):
        request = {**self.base, "study_id": self.study_id, **spec}
        job_id = _identity(request)
        directory = self.output / job_id
        directory.mkdir(exist_ok=True)
        existing = [r for r in self.reservations if r["job_id"] == job_id]
        for reservation in reversed(existing):
            attempt = directory / reservation["attempt"]
            commit = attempt / "result.json"
            if commit.exists():
                result = _read(commit)
                if result["status"] == "complete" and result["job_id"] == job_id and _valid_artifacts(attempt, result):
                    return self._record(job_id, attempt, result)
            else:
                # An orphaned worker result is deliberately not reused or made eligible.
                self._finish(attempt, request, job_id, None, "interrupted", None)
        charge = self.plan["limits"]["seconds"]
        spent = sum(r["reserved_seconds"] for r in self.reservations)
        trial = spec["candidate"]
        trial_spent = sum(r["reserved_seconds"] for r in self.reservations if r["candidate"] == trial)
        if (len(existing) >= self.plan["attempts_per_job"]
                or len(self.reservations) >= self.plan["max_attempts"]
                or spent + charge > self.plan["study_seconds"]
                or trial_spent + charge > self.plan["trial_seconds"]):
            result = {"status": "blocked_budget", "stage": spec["stage"], "candidate": trial,
                      "seed": spec["seed"], "step": spec.get("step"),
                      "disruption_seed": spec.get("disruption_seed")}
            return self._record(job_id, None, result)
        attempt_number = 1 + max((int(p.name.split("-")[1]) for p in directory.glob("attempt-*")), default=0)
        attempt = directory / f"attempt-{attempt_number:03}"
        attempt.mkdir()
        reservation = {
            "job_id": job_id, "candidate": trial, "attempt": attempt.name,
            "registered_at": _now(), "reserved_seconds": charge,
        }
        _write(attempt / "request.json", request)
        _write(attempt / "reservation.json", reservation)
        self.reservations.append(reservation)
        started = perf_counter()
        try:
            code = _launch(request, attempt, self.lock_descriptor, charge)
            reason = None if code == 0 else f"worker_exit_{code}"
        except subprocess.TimeoutExpired:
            reason = "deadline"
        except OSError:
            reason = "worker_launch_failed"
        result = self._finish(attempt, request, job_id, attempt / "worker_result.json", reason,
                              perf_counter() - started)
        return self._record(job_id, attempt, result)

    def _finish(self, attempt, request, job_id, draft, reason, elapsed):
        result = _read(draft) if draft is not None and draft.exists() else {}
        if reason is None and (result.get("status") != "complete" or not _valid_artifacts(attempt, result)):
            reason = "invalid_worker_result"
        if reason is not None:
            try:
                _failure_rows(attempt, request, reason)
            except OSError:
                result["failure_rows_unavailable"] = True
            result["artifacts"] = {
                p.name: sha256(p) for p in attempt.iterdir()
                if p.suffix in (".parquet", ".pt", ".joblib") and p.is_file()
            }
        result.update({
            "job_id": job_id, "stage": request["stage"], "candidate": request["candidate"],
            "seed": request["seed"], "step": request.get("step"), "disruption_seed": request.get("disruption_seed"),
            "status": "complete" if reason is None else "failed",
            "failure": reason, "completed_at": _now(), "elapsed_seconds": elapsed,
        })
        _write(attempt / "result.json", result)
        return result

    def _record(self, job_id, attempt, result):
        path = str(attempt.relative_to(self.output)) if attempt is not None else None
        self.jobs[job_id] = {"attempt": path, **result}
        return attempt, result


def match_fits(left, right, common_support):
    fields = (*EPOCH_FIELDS, "auxiliary_targets_sha256") if common_support else EPOCH_FIELDS
    if any(left[key] != right[key] for key in FIT_FIELDS):
        return False
    if len(left["epochs"]) != len(right["epochs"]):
        return False
    return all(all(a[key] == b[key] for key in fields) for a, b in zip(left["epochs"], right["epochs"]))


def run_study(prepared, output, specification):
    plan = normalize_plan(specification)
    prepared, output = Path(prepared).resolve(), Path(output).resolve()
    if output.is_relative_to(prepared):
        raise ValueError("Keep study outputs outside the prepared input directory")
    output.mkdir(parents=True, exist_ok=True)
    with _lock(output) as descriptor:
        study = Study(prepared, output, plan, descriptor)
        fits, matching = {}, []
        for candidate in plan["candidates"]:
            common = {k: candidate[k] for k in ("model", "variant", "settings")}
            common["candidate"] = candidate["name"]
            for seed in candidate["seeds"]:
                job = {**common, "seed": seed}
                location, fit = study.run_job({**job, "stage": "fit", "checkpoints": candidate["checkpoints"]})
                fits[(candidate["name"], seed)] = fit
                if fit["status"] != "complete":
                    continue
                for step in candidate["checkpoints"]:
                    filename = fit["checkpoints"][str(step)]
                    interventions = [None] if candidate["disruption_seed"] is None else [None, candidate["disruption_seed"]]
                    for intervention in interventions:
                        study.run_job({
                            **job, "stage": "score", "step": step, "disruption_seed": intervention,
                            "checkpoint": str(location / filename), "checkpoint_sha256": fit["artifacts"][filename],
                        })
                print(f"Processed {candidate['name']} seed {seed}", flush=True)
        candidates = {c["name"]: c for c in plan["candidates"]}
        for left, right in plan["pairs"]:
            a, b = candidates[left], candidates[right]
            for seed in a["seeds"]:
                fit_a, fit_b = fits[(left, seed)], fits[(right, seed)]
                matched = (fit_a["status"] == fit_b["status"] == "complete"
                           and match_fits(fit_a, fit_b, PAIR_VARIANTS[(a["variant"], b["variant"])]))
                matching.append({"arms": [left, right], "seed": seed, "matched": matched})
        complete = all(job["status"] == "complete" for job in study.jobs.values()) and all(
            pair["matched"] for pair in matching
        )
        summary = {
            "study_id": study.study_id, "mode": plan["mode"], "split": study.base["split"], "complete": complete,
            "attempt_count": len(study.reservations),
            "reserved_seconds": sum(r["reserved_seconds"] for r in study.reservations),
            "jobs": study.jobs, "matching": matching,
        }
        _write(output / "summary.json", summary)
    return summary


def eligible_selection(summary, candidate_names, seeds, steps):
    """Return eligible mean pooled APs for a candidate or matched pair."""
    if summary["mode"] != "validation":
        raise ValueError("Selection requires a validation study")
    if not candidate_names or not seeds or not steps:
        raise ValueError("Provide all candidates, seeds and steps for selection")
    if len(candidate_names) == 2:
        matched = {pair["seed"] for pair in summary["matching"]
                   if pair["arms"] == list(candidate_names) and pair["matched"]}
        if matched != set(seeds):
            return {}
    elif len(candidate_names) != 1:
        raise ValueError("Select a single candidate or a matched pair")
    scores = {}
    for job in summary["jobs"].values():
        ap = job.get("ap")
        if (job["stage"] == "score" and job["status"] == "complete" and job["disruption_seed"] is None
                and job.get("evaluator_valid") and job.get("both_classes_present")
                and ap is not None and isfinite(ap)):
            scores[(job["candidate"], job["seed"], job["step"])] = ap
    eligible = {}
    for step in steps:
        keys = [(name, seed, step) for name in candidate_names for seed in seeds]
        if all(key in scores for key in keys):
            eligible[step] = sum(scores[key] for key in keys) / len(keys)
    return eligible


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    summary = run_study(args.prepared_root, args.output_root, _read(args.plan))
    return 0 if summary["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
