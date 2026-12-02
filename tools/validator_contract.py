"""Common evidence input contract, calibrated container, and strict validation helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


VALID_SCOPES = frozenset({"pair", "src", "dst", "event", "cross_relation"})
VALID_REFERENCES = frozenset({"self_history", "peer_group", "relation_global", "other_relation"})
FORBIDDEN_COLUMNS = frozenset(
    {"label", "labels", "incident_id", "incident_ids", "scenario_id", "scenario_ids"}
)


def validate_no_forbidden_columns(names: Iterable[str]) -> None:
    """Reject any ground-truth or incident identifier columns."""
    bad = [str(name) for name in names if str(name).strip().lower() in FORBIDDEN_COLUMNS]
    if bad:
        raise ValueError(f"Forbidden ground-truth/identifier columns present: {sorted(set(bad))}")


def _freeze_array(arr: np.ndarray, dtype: np.dtype | type, name: str) -> np.ndarray:
    out = np.array(arr, dtype=dtype, copy=True)
    out.setflags(write=False)
    return out


@dataclass(frozen=True)
class EvidenceNodeSpec:
    """Metadata describing a single evidence question node."""

    evidence_id: str
    scope: str
    reference: str

    def __post_init__(self) -> None:
        if not isinstance(self.evidence_id, str) or not self.evidence_id.strip():
            raise ValueError("evidence_id must be a non-empty string")
        validate_no_forbidden_columns([self.evidence_id])
        if self.scope not in VALID_SCOPES:
            raise ValueError(
                f"Invalid scope {self.scope!r} for {self.evidence_id!r}; expected one of {sorted(VALID_SCOPES)}"
            )
        if self.reference not in VALID_REFERENCES:
            raise ValueError(
                f"Invalid reference {self.reference!r} for {self.evidence_id!r}; "
                f"expected one of {sorted(VALID_REFERENCES)}"
            )


@dataclass(frozen=True)
class EvidenceBundle:
    """Validated, causal, label-free evidence batch (N events x M evidence nodes)."""

    nodes: tuple[EvidenceNodeSpec, ...]
    event_idx: np.ndarray
    timestamp: np.ndarray
    relation_id: np.ndarray
    raw_value: np.ndarray
    availability: np.ndarray
    support: np.ndarray
    earliest_usable_time: np.ndarray
    extra_columns: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.nodes, tuple):
            object.__setattr__(self, "nodes", tuple(self.nodes))
        if len(self.nodes) == 0:
            raise ValueError("EvidenceBundle requires at least one EvidenceNodeSpec")
        ids = [n.evidence_id for n in self.nodes]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate evidence_id in EvidenceBundle.nodes")
        validate_no_forbidden_columns(self.extra_columns)

        event_idx = np.asarray(self.event_idx)
        timestamp = np.asarray(self.timestamp)
        relation_id = np.asarray(self.relation_id)
        raw_value = np.asarray(self.raw_value)
        avail_raw = np.asarray(self.availability)
        support = np.asarray(self.support)
        earliest = np.asarray(self.earliest_usable_time)

        if event_idx.ndim != 1 or timestamp.ndim != 1 or relation_id.ndim != 1:
            raise ValueError("event_idx, timestamp, and relation_id must be 1D arrays")
        n_events = event_idx.shape[0]
        n_nodes = len(self.nodes)
        if timestamp.shape != (n_events,) or relation_id.shape != (n_events,):
            raise ValueError("timestamp and relation_id must match event_idx length")

        expected_2d = (n_events, n_nodes)
        for name, arr in (
            ("raw_value", raw_value),
            ("availability", avail_raw),
            ("support", support),
            ("earliest_usable_time", earliest),
        ):
            if arr.shape != expected_2d:
                raise ValueError(f"{name} must have shape {expected_2d}, got {arr.shape}")

        if avail_raw.dtype != np.bool_:
            if not np.issubdtype(avail_raw.dtype, np.integer):
                raise ValueError(f"availability must be bool or 0/1 integer, got {avail_raw.dtype}")
            if n_events > 0 and not np.all((avail_raw == 0) | (avail_raw == 1)):
                raise ValueError("availability integer entries must be strictly 0 or 1")

        availability = _freeze_array(avail_raw.astype(bool), np.bool_, "availability")
        event_idx_f = _freeze_array(event_idx, np.int64, "event_idx")
        timestamp_f = _freeze_array(timestamp, np.int64, "timestamp")
        relation_id_f = _freeze_array(relation_id, np.int64, "relation_id")
        raw_value_f = _freeze_array(raw_value, np.float64, "raw_value")
        support_f = _freeze_array(support, np.float64, "support")
        earliest_f = _freeze_array(earliest, np.int64, "earliest_usable_time")

        if n_events > 0 and np.any(availability):
            active_raw = raw_value_f[availability]
            if not np.all(np.isfinite(active_raw)):
                n_bad = int(np.sum(~np.isfinite(active_raw)))
                raise ValueError(f"raw_value contains {n_bad} non-finite values where availability == 1")

            ts_b = np.broadcast_to(timestamp_f[:, None], expected_2d)
            active_earliest = earliest_f[availability]
            active_ts = ts_b[availability]
            violations = active_earliest > active_ts
            if np.any(violations):
                n_viol = int(np.sum(violations))
                max_lag = int(np.max(active_earliest[violations] - active_ts[violations]))
                raise ValueError(
                    f"Causal compliance violation: {n_viol} active entries have "
                    f"earliest_usable_time > timestamp (max future lag = {max_lag})"
                )

            active_support = support_f[availability]
            defined_support = active_support[~np.isnan(active_support)]
            if np.any(~np.isfinite(defined_support)) or np.any(defined_support < 0.0):
                raise ValueError("Active non-NaN support entries must be finite and >= 0")

        object.__setattr__(self, "event_idx", event_idx_f)
        object.__setattr__(self, "timestamp", timestamp_f)
        object.__setattr__(self, "relation_id", relation_id_f)
        object.__setattr__(self, "raw_value", raw_value_f)
        object.__setattr__(self, "availability", availability)
        object.__setattr__(self, "support", support_f)
        object.__setattr__(self, "earliest_usable_time", earliest_f)

    @property
    def n_events(self) -> int:
        return int(self.event_idx.shape[0])

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def evidence_ids(self) -> tuple[str, ...]:
        return tuple(n.evidence_id for n in self.nodes)

    @classmethod
    def create(
        cls,
        nodes: Sequence[EvidenceNodeSpec],
        event_idx: np.ndarray,
        timestamp: np.ndarray,
        relation_id: np.ndarray,
        raw_value: np.ndarray,
        availability: np.ndarray,
        earliest_usable_time: np.ndarray,
        support: np.ndarray | None = None,
        extra_columns: Sequence[str] = (),
    ) -> EvidenceBundle:
        """Construct an EvidenceBundle, filling support with NaN if omitted."""
        raw_arr = np.asarray(raw_value, dtype=np.float64)
        if support is None:
            support_arr = np.full(raw_arr.shape, np.nan, dtype=np.float64)
        else:
            support_arr = np.asarray(support, dtype=np.float64)
        return cls(
            nodes=tuple(nodes),
            event_idx=np.asarray(event_idx, dtype=np.int64),
            timestamp=np.asarray(timestamp, dtype=np.int64),
            relation_id=np.asarray(relation_id, dtype=np.int64),
            raw_value=raw_arr,
            availability=np.asarray(availability),
            support=support_arr,
            earliest_usable_time=np.asarray(earliest_usable_time, dtype=np.int64),
            extra_columns=tuple(extra_columns),
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], nodes: Sequence[EvidenceNodeSpec]) -> EvidenceBundle:
        """Build an EvidenceBundle from a mapping while rejecting forbidden columns."""
        validate_no_forbidden_columns(data.keys())
        required = {"event_idx", "timestamp", "relation_id", "raw_value", "availability", "earliest_usable_time"}
        missing = sorted(required - set(data.keys()))
        if missing:
            raise ValueError(f"Missing required EvidenceBundle keys: {missing}")
        extra = tuple(sorted(set(data.keys()) - required - {"support"}))
        return cls.create(
            nodes=nodes,
            event_idx=data["event_idx"],
            timestamp=data["timestamp"],
            relation_id=data["relation_id"],
            raw_value=data["raw_value"],
            availability=data["availability"],
            earliest_usable_time=data["earliest_usable_time"],
            support=data.get("support"),
            extra_columns=extra,
        )


@dataclass(frozen=True)
class CalibratedEvidence:
    """Stage A calibrated evidence coordinates (higher u and z = more anomalous)."""

    nodes: tuple[EvidenceNodeSpec, ...]
    event_idx: np.ndarray
    timestamp: np.ndarray
    relation_id: np.ndarray
    availability: np.ndarray
    p_raw: np.ndarray
    p_shrunk: np.ndarray
    u: np.ndarray
    z: np.ndarray
    m0: float
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.nodes, tuple):
            object.__setattr__(self, "nodes", tuple(self.nodes))
        n_events = int(self.event_idx.shape[0])
        n_nodes = len(self.nodes)
        shape = (n_events, n_nodes)

        availability = _freeze_array(np.asarray(self.availability, dtype=bool), np.bool_, "availability")
        p_raw = _freeze_array(self.p_raw, np.float64, "p_raw")
        p_shrunk = _freeze_array(self.p_shrunk, np.float64, "p_shrunk")
        u = _freeze_array(self.u, np.float64, "u")
        z = _freeze_array(self.z, np.float64, "z")

        for name, arr in (("p_raw", p_raw), ("p_shrunk", p_shrunk), ("u", u), ("z", z)):
            if arr.shape != shape:
                raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")

        if n_events > 0 and np.any(availability):
            for name, arr in (("p_raw", p_raw), ("p_shrunk", p_shrunk)):
                vals = arr[availability]
                if not np.all(np.isfinite(vals)) or np.any(vals <= 0.0) or np.any(vals > 1.0):
                    raise ValueError(f"{name} must be finite and in (0, 1] where availability == 1")
            u_vals = u[availability]
            if not np.all(np.isfinite(u_vals)) or np.any(u_vals < 0.0):
                raise ValueError("u must be finite and >= 0 where availability == 1")
            z_vals = z[availability]
            if not np.all(np.isfinite(z_vals)):
                raise ValueError("z must be finite where availability == 1")

        object.__setattr__(self, "event_idx", _freeze_array(self.event_idx, np.int64, "event_idx"))
        object.__setattr__(self, "timestamp", _freeze_array(self.timestamp, np.int64, "timestamp"))
        object.__setattr__(self, "relation_id", _freeze_array(self.relation_id, np.int64, "relation_id"))
        object.__setattr__(self, "availability", availability)
        object.__setattr__(self, "p_raw", p_raw)
        object.__setattr__(self, "p_shrunk", p_shrunk)
        object.__setattr__(self, "u", u)
        object.__setattr__(self, "z", z)

    @property
    def n_events(self) -> int:
        return int(self.event_idx.shape[0])

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def evidence_ids(self) -> tuple[str, ...]:
        return tuple(n.evidence_id for n in self.nodes)


def validate_scores(scores: np.ndarray, n_events: int) -> np.ndarray:
    """Validate final validator output: 1D finite float64 of shape (n_events,)."""
    out = np.asarray(scores, dtype=np.float64)
    if out.shape != (n_events,):
        raise ValueError(f"Expected score shape ({n_events},), got {out.shape}")
    if n_events > 0 and not np.all(np.isfinite(out)):
        n_bad = int(np.sum(~np.isfinite(out)))
        raise ValueError(f"Validator produced {n_bad} non-finite scores")
    return out


def dumps_strict_json(obj: Any) -> str:
    """Serialize JSON strictly with allow_nan=False."""
    return json.dumps(obj, allow_nan=False, indent=2, sort_keys=True)
