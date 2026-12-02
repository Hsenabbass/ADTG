"""Stage A train-only per-relation upper-tail ECDF calibration and support shrinkage."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from scipy.stats import norm

from validator_contract import CalibratedEvidence, EvidenceBundle, EvidenceNodeSpec


logger = logging.getLogger(__name__)


class EvidenceCalibrator:
    """Fit per-relation upper-tail ECDFs on unlabeled train evidence and freeze for scoring."""

    def __init__(self, m0: float = 5.0, z_clip: float = 6.0) -> None:
        if m0 < 0.0 or not np.isfinite(m0):
            raise ValueError(f"m0 must be finite and >= 0, got {m0}")
        if z_clip <= 0.0 or not np.isfinite(z_clip):
            raise ValueError(f"z_clip must be finite and > 0, got {z_clip}")
        self.m0 = float(m0)
        self.z_clip = float(z_clip)
        self.nodes: tuple[EvidenceNodeSpec, ...] | None = None
        self._sorted_tables: dict[int, tuple[np.ndarray, ...]] = {}
        self._fitted = False
        self.fit_diagnostics: dict[str, Any] = {}

    def fit(self, train_bundle: EvidenceBundle) -> EvidenceCalibrator:
        """Fit sorted train reference arrays per (relation_id, evidence_node) without labels."""
        if train_bundle.n_events == 0:
            raise ValueError("Cannot fit EvidenceCalibrator on an empty train bundle")

        self.nodes = train_bundle.nodes
        n_nodes = train_bundle.n_nodes
        unique_rels = np.unique(train_bundle.relation_id)

        tables: dict[int, tuple[np.ndarray, ...]] = {}
        empty_pairs: list[tuple[int, str]] = []
        rel_counts: dict[int, int] = {}

        for r_val in unique_rels:
            r = int(r_val)
            rel_mask = train_bundle.relation_id == r
            rel_counts[r] = int(np.sum(rel_mask))
            node_arrays: list[np.ndarray] = []
            for j in range(n_nodes):
                active = rel_mask & train_bundle.availability[:, j]
                vals = np.sort(train_bundle.raw_value[active, j].astype(np.float64))
                vals.setflags(write=False)
                if vals.size == 0:
                    empty_pairs.append((r, self.nodes[j].evidence_id))
                    logger.warning(
                        "Empty train support for relation_id=%d, node=%s; transform will fall back to p=0.5",
                        r,
                        self.nodes[j].evidence_id,
                    )
                node_arrays.append(vals)
            tables[r] = tuple(node_arrays)

        self._sorted_tables = tables
        self._fitted = True
        self.fit_diagnostics = {
            "n_train_events": train_bundle.n_events,
            "n_nodes": n_nodes,
            "relations": sorted(rel_counts.keys()),
            "relation_counts": rel_counts,
            "empty_relation_node_pairs": empty_pairs,
            "m0": self.m0,
            "z_clip": self.z_clip,
        }
        return self

    def transform(self, bundle: EvidenceBundle) -> CalibratedEvidence:
        """Map raw evidence to (p_raw, p_shrunk, u, z) using frozen train ECDFs."""
        if not self._fitted or self.nodes is None:
            raise RuntimeError("EvidenceCalibrator must be fitted before calling transform()")
        if bundle.nodes != self.nodes:
            raise ValueError("EvidenceBundle.nodes does not match fitted calibrator nodes")

        n_events = bundle.n_events
        n_nodes = bundle.n_nodes
        shape = (n_events, n_nodes)

        p_raw = np.full(shape, np.nan, dtype=np.float64)
        p_shrunk = np.full(shape, np.nan, dtype=np.float64)
        u = np.full(shape, np.nan, dtype=np.float64)
        z = np.full(shape, np.nan, dtype=np.float64)

        unseen_relations: list[int] = []
        empty_node_fallbacks: list[tuple[int, str]] = []

        for r_val in np.unique(bundle.relation_id):
            r = int(r_val)
            rel_mask = bundle.relation_id == r
            if r not in self._sorted_tables:
                unseen_relations.append(r)
                logger.warning("Unseen relation_id=%d during transform; falling back to p=0.5", r)
                for j in range(n_nodes):
                    active = rel_mask & bundle.availability[:, j]
                    p_raw[active, j] = 0.5
                continue

            node_tables = self._sorted_tables[r]
            for j in range(n_nodes):
                active = rel_mask & bundle.availability[:, j]
                if not np.any(active):
                    continue
                sorted_vals = node_tables[j]
                n_ref = sorted_vals.size
                if n_ref == 0:
                    empty_node_fallbacks.append((r, self.nodes[j].evidence_id))
                    logger.warning(
                        "Empty train reference for relation_id=%d, node=%s; falling back to p=0.5",
                        r,
                        self.nodes[j].evidence_id,
                    )
                    p_raw[active, j] = 0.5
                else:
                    idx = np.searchsorted(sorted_vals, bundle.raw_value[active, j], side="left")
                    count_ge = n_ref - idx
                    p_raw[active, j] = (1.0 + count_ge) / (1.0 + n_ref)

        avail = bundle.availability
        if n_events > 0 and np.any(avail):
            p_active = p_raw[avail]
            supp_active = bundle.support[avail]
            if self.m0 == 0.0:
                p_shrunk_active = p_active
            else:
                defined_supp = np.isfinite(supp_active)
                p_shrunk_active = np.where(
                    defined_supp,
                    (np.where(defined_supp, supp_active, 0.0) * p_active + self.m0 * 0.5)
                    / (np.where(defined_supp, supp_active, 0.0) + self.m0),
                    p_active,
                )
            p_shrunk[avail] = p_shrunk_active
            u[avail] = -np.log(p_shrunk_active)
            # norm.isf(p) == norm.ppf(1 - p) without catastrophic cancellation near p = 0.
            z[avail] = np.clip(norm.isf(p_shrunk_active), -self.z_clip, self.z_clip)

        diagnostics = {
            "n_events": n_events,
            "m0": self.m0,
            "z_clip": self.z_clip,
            "unseen_relations": sorted(set(unseen_relations)),
            "empty_node_fallbacks": sorted(set(empty_node_fallbacks)),
            "zero_evidence_events": int(np.sum(~np.any(avail, axis=1))) if n_events > 0 else 0,
        }
        return CalibratedEvidence(
            nodes=bundle.nodes,
            event_idx=bundle.event_idx,
            timestamp=bundle.timestamp,
            relation_id=bundle.relation_id,
            availability=avail,
            p_raw=p_raw,
            p_shrunk=p_shrunk,
            u=u,
            z=z,
            m0=self.m0,
            diagnostics=diagnostics,
        )
