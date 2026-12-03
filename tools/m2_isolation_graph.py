"""Isolation Graph self-supervised objective and TGN trainer for M2.2."""

from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import file_context_tgn as tgn
from file_context_baselines import dump
import matched_r_training as model_code
from m2_preprocessing import HISTORY_FAMILIES, SCOPES, TypedPreprocessing


EULER_GAMMA = 0.5772156649015329
EPS = 1e-6


def c_factor(n: float | np.ndarray) -> float | np.ndarray:
    """Liu et al. (ICDM 2008) average path length adjustment for BST of size n."""
    arr = np.asarray(n, dtype=np.float64)
    out = np.zeros_like(arr, dtype=np.float64)
    gt2 = arr > 2.0
    if np.any(gt2):
        m = arr[gt2]
        h = np.log(m - 1.0) + EULER_GAMMA
        out[gt2] = 2.0 * h - 2.0 * (m - 1.0) / m
    eq2 = arr == 2.0
    if np.any(eq2):
        out[eq2] = 1.0
    return float(out) if np.ndim(n) == 0 else out


@dataclass(frozen=True)
class Question:
    """Schema-agnostic internal tree split candidate."""

    col: int
    scope: str
    rel_idx: int
    is_cross: bool
    family: str
    name: str


@dataclass(frozen=True)
class RelationFeatureCatalog:
    """Non-pooled M2.1 per-relation history matrix and strict withholding slices."""

    relation_names: tuple[str, ...]
    names: tuple[str, ...]
    families: tuple[str, ...]
    raw_values: np.ndarray  # (N, F) float32, NaN = unavailable
    available: np.ndarray  # (N, F) bool
    rel_cols: tuple[np.ndarray, ...]  # per relation r': columns zeroed when masking r'
    q_ord: tuple[tuple[Question, ...], ...]  # per focal r: ordinary split pool
    q_cross: tuple[tuple[tuple[Question, ...], ...], ...]  # q_cross[r][r']
    norm_values: np.ndarray  # (N, F) float32 standardized on train, 0 where NaN
    avail_float: np.ndarray  # (N, F) float32 (1.0 / 0.0)
    focal_attrs: np.ndarray  # (N, D_f) float32 observable current-event attributes

    @property
    def n_relations(self) -> int:
        return len(self.relation_names)

    @property
    def n_features(self) -> int:
        return self.raw_values.shape[1]

    @classmethod
    def build(
        cls,
        prep: TypedPreprocessing,
        query,
        focal_relation: np.ndarray,
        focal_marks: dict[str, np.ndarray],
        base_focal_attrs: np.ndarray,
        train_slice: slice,
    ) -> "RelationFeatureCatalog":
        """Extract M2.1 history (pooled excluded) and split by relation role."""
        schema, blocks = prep.summarize_history(
            query, focal_relation, focal_marks, include_groups=False
        )
        rel_names = tuple(prep.names)
        rel_to_idx = {name: i for i, name in enumerate(rel_names)}

        kept_names: list[str] = []
        kept_families: list[str] = []
        kept_cols: list[np.ndarray] = []
        col_rel: list[int] = []
        col_scope: list[str] = []
        extra_focal_cols: list[np.ndarray] = []

        # Track context value/* / out_of_vocabulary / available as current focal attrs.
        focal_context_suffixes = ("/out_of_vocabulary", "/available", "/value")

        for family, cols, mat in zip(HISTORY_FAMILIES, schema, blocks, strict=True):
            for j, fname in enumerate(cols):
                col_vec = mat[:, j]
                if fname.startswith("pooled/"):
                    continue
                if family == "structural" and (
                    fname.endswith("/exposure") or fname.endswith("/reference_windows")
                ):
                    extra_focal_cols.append(np.nan_to_num(col_vec, nan=0.0).astype(np.float32))
                    continue
                if fname.startswith("previous/"):
                    # previous/{other}/pair/{stat}
                    parts = fname.split("/")
                    if len(parts) < 4 or parts[1] not in rel_to_idx or parts[2] != "pair":
                        raise ValueError(f"Unexpected cross-relation feature name: {fname}")
                    r_idx = rel_to_idx[parts[1]]
                    scope = "pair"
                else:
                    prefix, _, rest = fname.partition("/")
                    if prefix not in rel_to_idx:
                        raise ValueError(f"Unexpected non-relation feature name: {fname}")
                    r_idx = rel_to_idx[prefix]
                    if family == "context":
                        # Mark columns: {rel}/{mark}/value/* or /out_of_vocabulary or /available
                        if "/value/" in fname or any(fname.endswith(s) for s in focal_context_suffixes):
                            extra_focal_cols.append(
                                np.nan_to_num(col_vec, nan=0.0).astype(np.float32)
                            )
                            continue
                        # Remaining context history: {rel}/{mark}/{scope}/...
                        parts = rest.split("/")
                        scope = parts[1] if len(parts) >= 3 and parts[1] in SCOPES else "relation"
                    else:
                        scope = rest.partition("/")[0]
                        if scope not in SCOPES:
                            raise ValueError(f"Unexpected scope in {fname}")

                kept_names.append(fname)
                kept_families.append(family)
                kept_cols.append(col_vec)
                col_rel.append(r_idx)
                col_scope.append(scope)

        if any(name.startswith("pooled/") for name in kept_names):
            raise AssertionError("Pooled features must be excluded from Isolation Graph")

        n_events = len(focal_relation)
        raw_values = (
            np.column_stack(kept_cols).astype(np.float32)
            if kept_cols
            else np.empty((n_events, 0), dtype=np.float32)
        )
        available = np.isfinite(raw_values)
        col_rel_arr = np.asarray(col_rel, dtype=np.int64)
        rel_cols = tuple(np.flatnonzero(col_rel_arr == r) for r in range(len(rel_names)))

        q_ord_all = []
        q_cross_all = []
        for focal_r in range(len(rel_names)):
            ord_list = []
            cross_lists = [[] for _ in range(len(rel_names))]
            for idx, (fname, fam, r_idx, scope) in enumerate(
                zip(kept_names, kept_families, col_rel, col_scope, strict=True)
            ):
                if scope not in SCOPES:
                    continue
                if r_idx == focal_r:
                    # Context marks and per-relation features are focal-eligible, exclude previous/*.
                    if not fname.startswith("previous/"):
                        ord_list.append(Question(idx, scope, r_idx, False, fam, fname))
                else:
                    # Cross-relation pool: exclude context marks (only defined on focal relation).
                    if fam != "context":
                        cross_lists[r_idx].append(Question(idx, scope, r_idx, True, fam, fname))
            q_ord_all.append(tuple(ord_list))
            q_cross_all.append(tuple(tuple(cl) for cl in cross_lists))

        # Standardize strictly on unlabeled training split finite entries.
        train_raw = raw_values[train_slice]
        train_av = available[train_slice]
        n_feat = raw_values.shape[1]
        mean = np.zeros(n_feat, dtype=np.float32)
        std = np.ones(n_feat, dtype=np.float32)
        for col_i in range(n_feat):
            vals = train_raw[train_av[:, col_i], col_i]
            if len(vals):
                mean[col_i] = float(np.mean(vals))
                s = float(np.std(vals))
                std[col_i] = s if s > 1e-4 else 1.0
        norm_values = np.where(available, (raw_values - mean) / std, 0.0).astype(np.float32)
        norm_values = np.clip(norm_values, -10.0, 10.0)
        avail_float = available.astype(np.float32)

        focal_parts = [np.asarray(base_focal_attrs, dtype=np.float32)]
        if extra_focal_cols:
            focal_parts.append(np.column_stack(extra_focal_cols).astype(np.float32))
        focal_attrs = np.column_stack(focal_parts).astype(np.float32)

        return cls(
            relation_names=rel_names,
            names=tuple(kept_names),
            families=tuple(kept_families),
            raw_values=raw_values,
            available=available,
            rel_cols=rel_cols,
            q_ord=tuple(q_ord_all),
            q_cross=tuple(q_cross_all),
            norm_values=norm_values,
            avail_float=avail_float,
            focal_attrs=focal_attrs,
        )


@dataclass
class TraceResult:
    """Vectorized path traces through a focal relation's forest."""

    node_ids: np.ndarray  # (N_r, T, H_max) int64 internal node index [0..N_int-1]
    mask_rels: np.ndarray  # (N_r, T, H_max) int64 relation index to withhold
    is_cross: np.ndarray  # (N_r, T, H_max) bool True if Q_R node
    branches: np.ndarray  # (N_r, T, H_max) float32 (0=Left, 1=Right)
    depths: np.ndarray  # (N_r, T, H_max) float32 node depth d_j >= 0
    valid: np.ndarray  # (N_r, T, H_max) bool True if node reached AND feature available
    direct_lengths: np.ndarray  # (N_r, T) float64 path length h_t(e) with c(n_j)
    direct_scores: np.ndarray  # (N_r,) float64 2^(-mean_t(h_t)/c(psi))


@dataclass
class FlatTreeForest:
    """Packed random isolation forest for one focal relation."""

    focal_rel: int
    trees: int
    psi_used: int
    max_depth: int
    root_ids: np.ndarray  # (T,) int64
    is_leaf: np.ndarray  # (N_nodes,) bool
    node_n: np.ndarray  # (N_nodes,) int64
    node_depth: np.ndarray  # (N_nodes,) int64
    node_col: np.ndarray  # (N_nodes,) int64
    node_thresh: np.ndarray  # (N_nodes,) float32
    node_left: np.ndarray  # (N_nodes,) int64
    node_right: np.ndarray  # (N_nodes,) int64
    node_mask_rel: np.ndarray  # (N_nodes,) int64
    node_is_cross: np.ndarray  # (N_nodes,) bool
    internal_idx: np.ndarray  # (N_nodes,) int64 (-1 for leaves)
    internal_nodes: np.ndarray  # (N_int,) int64 node ids in [0..N_nodes-1]
    n_internal: int
    depth_levels: tuple[np.ndarray, ...]  # node ids grouped by depth 0..H_max

    @classmethod
    def fit(
        cls,
        focal_rel: int,
        raw_values: np.ndarray,
        available: np.ndarray,
        train_rows_r: np.ndarray,
        q_ord: tuple[Question, ...],
        q_cross_by_rel: tuple[tuple[Question, ...], ...],
        *,
        trees: int,
        psi: int,
        max_depth: int,
        use_cross: bool,
        rng: np.random.Generator,
    ) -> "FlatTreeForest":
        n_train = len(train_rows_r)
        psi_used = min(psi, n_train) if n_train > 0 else 1

        ord_cols = np.array([q.col for q in q_ord], dtype=np.int64)
        nonempty_cross = [
            (r_idx, np.array([q.col for q in qs], dtype=np.int64))
            for r_idx, qs in enumerate(q_cross_by_rel)
            if r_idx != focal_rel and len(qs) > 0
        ]

        is_leaf_list: list[bool] = []
        n_list: list[int] = []
        depth_list: list[int] = []
        col_list: list[int] = []
        thresh_list: list[float] = []
        left_list: list[int] = []
        right_list: list[int] = []
        mask_rel_list: list[int] = []
        cross_list: list[bool] = []

        def new_leaf(n_j: int, depth: int) -> int:
            nid = len(is_leaf_list)
            is_leaf_list.append(True)
            n_list.append(n_j)
            depth_list.append(depth)
            col_list.append(0)
            thresh_list.append(0.0)
            left_list.append(-1)
            right_list.append(-1)
            mask_rel_list.append(focal_rel)
            cross_list.append(False)
            return nid

        def eligible_cols(sub_idx: np.ndarray, cand_cols: np.ndarray) -> np.ndarray:
            if not len(cand_cols) or len(sub_idx) < 2:
                return np.empty(0, dtype=np.int64)
            av_sub = available[sub_idx][:, cand_cols]
            counts = av_sub.sum(axis=0)
            keep = np.flatnonzero(counts >= 2)
            valid = []
            for k in keep:
                c = cand_cols[k]
                vals = raw_values[sub_idx[av_sub[:, k]], c]
                if vals.min() < vals.max():
                    valid.append(c)
            return np.asarray(valid, dtype=np.int64)

        def build(sub_idx: np.ndarray, depth: int) -> int:
            n_j = len(sub_idx)
            if depth >= max_depth or n_j <= 1:
                return new_leaf(n_j, depth)

            ask_cross = use_cross and bool(nonempty_cross) and (rng.random() < 0.5)
            if ask_cross:
                r_idx, pool_cols = nonempty_cross[int(rng.integers(0, len(nonempty_cross)))]
                rel_role = r_idx
            else:
                pool_cols = ord_cols
                rel_role = focal_rel

            cand = eligible_cols(sub_idx, pool_cols)
            if not len(cand):
                return new_leaf(n_j, depth)

            chosen_col = int(cand[int(rng.integers(0, len(cand)))])
            av_mask = available[sub_idx, chosen_col]
            av_rows = sub_idx[av_mask]
            vals = raw_values[av_rows, chosen_col]
            vmin, vmax = float(vals.min()), float(vals.max())
            if not vmin < vmax:
                return new_leaf(n_j, depth)
            tau = float(rng.uniform(vmin, vmax))
            go_right = vals >= tau
            left_rows = av_rows[~go_right]
            right_rows = av_rows[go_right]

            nid = len(is_leaf_list)
            is_leaf_list.append(False)
            n_list.append(n_j)
            depth_list.append(depth)
            col_list.append(chosen_col)
            thresh_list.append(tau)
            left_list.append(-1)
            right_list.append(-1)
            mask_rel_list.append(rel_role)
            cross_list.append(bool(ask_cross))

            left_id = build(left_rows, depth + 1)
            right_id = build(right_rows, depth + 1)
            left_list[nid] = left_id
            right_list[nid] = right_id
            return nid

        roots = np.empty(trees, dtype=np.int64)
        for t in range(trees):
            if n_train == 0:
                roots[t] = new_leaf(0, 0)
            elif n_train <= psi_used:
                roots[t] = build(train_rows_r.copy(), 0)
            else:
                sub = rng.choice(train_rows_r, size=psi_used, replace=False)
                roots[t] = build(sub, 0)

        is_leaf_arr = np.asarray(is_leaf_list, dtype=bool)
        internal_nodes = np.flatnonzero(~is_leaf_arr)
        internal_idx = np.full(len(is_leaf_arr), -1, dtype=np.int64)
        internal_idx[internal_nodes] = np.arange(len(internal_nodes), dtype=np.int64)
        depth_arr = np.asarray(depth_list, dtype=np.int64)
        depth_levels = tuple(np.flatnonzero(depth_arr == d) for d in range(max_depth + 1))

        return cls(
            focal_rel=focal_rel,
            trees=trees,
            psi_used=psi_used,
            max_depth=max_depth,
            root_ids=roots,
            is_leaf=is_leaf_arr,
            node_n=np.asarray(n_list, dtype=np.int64),
            node_depth=depth_arr,
            node_col=np.asarray(col_list, dtype=np.int64),
            node_thresh=np.asarray(thresh_list, dtype=np.float32),
            node_left=np.asarray(left_list, dtype=np.int64),
            node_right=np.asarray(right_list, dtype=np.int64),
            node_mask_rel=np.asarray(mask_rel_list, dtype=np.int64),
            node_is_cross=np.asarray(cross_list, dtype=bool),
            internal_idx=internal_idx,
            internal_nodes=internal_nodes,
            n_internal=len(internal_nodes),
            depth_levels=depth_levels,
        )

    def trace_paths(self, raw_values_r: np.ndarray, avail_r: np.ndarray) -> TraceResult:
        """Trace events of this focal relation down all trees and compute direct scores."""
        n_ev = len(raw_values_r)
        t_cnt = self.trees
        h_max = self.max_depth
        node_ids = np.zeros((n_ev, t_cnt, h_max), dtype=np.int64)
        mask_rels = np.zeros((n_ev, t_cnt, h_max), dtype=np.int64)
        is_cross = np.zeros((n_ev, t_cnt, h_max), dtype=bool)
        branches = np.zeros((n_ev, t_cnt, h_max), dtype=np.float32)
        depths = np.zeros((n_ev, t_cnt, h_max), dtype=np.float32)
        valid = np.zeros((n_ev, t_cnt, h_max), dtype=bool)

        curr = np.broadcast_to(self.root_ids[None, :], (n_ev, t_cnt)).copy()
        active = np.ones((n_ev, t_cnt), dtype=bool)
        row_ix = np.arange(n_ev, dtype=np.int64)[:, None]

        for d in range(h_max):
            not_leaf = ~self.is_leaf[curr]
            cols = self.node_col[curr]
            feat_av = avail_r[row_ix, cols] if raw_values_r.shape[1] > 0 else np.zeros_like(not_leaf)
            step = active & not_leaf & feat_av
            if not np.any(step):
                break
            e_ix, t_ix = np.nonzero(step)
            c_nodes = curr[e_ix, t_ix]
            node_ids[e_ix, t_ix, d] = self.internal_idx[c_nodes]
            mask_rels[e_ix, t_ix, d] = self.node_mask_rel[c_nodes]
            is_cross[e_ix, t_ix, d] = self.node_is_cross[c_nodes]
            depths[e_ix, t_ix, d] = d
            valid[e_ix, t_ix, d] = True

            vals = raw_values_r[e_ix, self.node_col[c_nodes]]
            go_right = vals >= self.node_thresh[c_nodes]
            branches[e_ix, t_ix, d] = go_right.astype(np.float32)
            curr[e_ix, t_ix] = np.where(go_right, self.node_right[c_nodes], self.node_left[c_nodes])
            active &= step

        direct_lengths = self.node_depth[curr].astype(np.float64) + c_factor(self.node_n[curr])
        denom = max(float(c_factor(self.psi_used)), EPS)
        direct_scores = np.power(2.0, -direct_lengths.mean(axis=1) / denom)
        return TraceResult(
            node_ids=node_ids,
            mask_rels=mask_rels,
            is_cross=is_cross,
            branches=branches,
            depths=depths,
            valid=valid,
            direct_lengths=direct_lengths,
            direct_scores=direct_scores,
        )

    def expected_depth_scores(self, p_right_internal: np.ndarray, avail_r: np.ndarray) -> np.ndarray:
        """Exact analytical E_{p_theta}[h_t(e)] -> 2^(-mean_h / c(psi)) across all T trees."""
        n_ev = len(avail_r)
        n_nodes = len(self.is_leaf)
        reach = np.zeros((n_ev, n_nodes), dtype=np.float64)
        reach[:, self.root_ids] = 1.0
        exp_len = np.zeros((n_ev,), dtype=np.float64)

        for d, nodes_d in enumerate(self.depth_levels):
            if not len(nodes_d):
                continue
            r_d = reach[:, nodes_d]
            leaves_mask = self.is_leaf[nodes_d]
            if np.any(leaves_mask):
                ln = nodes_d[leaves_mask]
                adj = (d + c_factor(self.node_n[ln]))[None, :]
                exp_len += (reach[:, ln] * adj).sum(axis=1)

            int_nodes = nodes_d[~leaves_mask]
            if not len(int_nodes):
                continue
            cols = self.node_col[int_nodes]
            av = avail_r[:, cols]
            # Nodes halted due to missing feature behave like external leaves at (d + c(n_j)).
            halt_prob = reach[:, int_nodes] * (~av)
            if np.any(halt_prob):
                adj = (d + c_factor(self.node_n[int_nodes]))[None, :]
                exp_len += (halt_prob * adj).sum(axis=1)

            go_prob = reach[:, int_nodes] * av
            i_idx = self.internal_idx[int_nodes]
            pr = p_right_internal[:, i_idx]
            pl = 1.0 - pr
            reach[:, self.node_left[int_nodes]] = go_prob * pl
            reach[:, self.node_right[int_nodes]] = go_prob * pr

        mean_h = exp_len / max(1, self.trees)
        denom = max(float(c_factor(self.psi_used)), EPS)
        return np.power(2.0, -mean_h / denom)


class IsolationTreeForest:
    """Collection of per-focal-relation FlatTreeForests."""

    def __init__(self, forests: tuple[FlatTreeForest, ...]):
        self.forests = forests

    @classmethod
    def fit(
        cls,
        catalog: RelationFeatureCatalog,
        train_relations: np.ndarray,
        train_offset: int,
        *,
        trees: int = 64,
        psi: int = 256,
        use_cross: bool = False,
        seed: int = 42,
    ) -> "IsolationTreeForest":
        max_depth = max(1, math.ceil(math.log2(max(2, psi))))
        rng = np.random.default_rng(seed + (10_000 if use_cross else 0))
        forests = []
        for r in range(catalog.n_relations):
            rows_r = train_offset + np.flatnonzero(train_relations == r)
            forests.append(
                FlatTreeForest.fit(
                    r,
                    catalog.raw_values,
                    catalog.available,
                    rows_r,
                    catalog.q_ord[r],
                    catalog.q_cross[r],
                    trees=trees,
                    psi=psi,
                    max_depth=max_depth,
                    use_cross=use_cross,
                    rng=rng,
                )
            )
        return cls(tuple(forests))


class IsolationGraphTGN(nn.Module):
    """Shared TGN memory backbone with relation-block masked readout heads."""

    def __init__(
        self,
        n_relations: int,
        n_actions: int,
        d_focal: int,
        n_hist_features: int,
        internal_counts: tuple[int, ...],
        rel_cols: tuple[np.ndarray, ...],
        *,
        hidden: int = tgn.MEMORY_SIZE,
        trunk_dim: int = 32,
    ):
        super().__init__()
        self.relations = n_relations
        self.hidden = hidden
        self.trunk_dim = trunk_dim
        self.n_hist_features = n_hist_features

        self.clock = nn.Linear(1, tgn.TIME_SIZE)
        with torch.no_grad():
            self.clock.weight[:, 0] = torch.logspace(0, -4, tgn.TIME_SIZE)
            self.clock.bias.zero_()
        self.update = nn.GRUCell(2 * hidden + tgn.TIME_SIZE + n_actions, hidden)

        # Input: focal_attrs + K*2*hidden node memories + masked X_norm (F) + masked A_float (F)
        d_in = d_focal + n_relations * 2 * hidden + 2 * n_hist_features
        self.trunk = nn.Sequential(
            nn.Linear(d_in, trunk_dim),
            nn.ReLU(),
            nn.Linear(trunk_dim, trunk_dim),
            nn.ReLU(),
        )
        # Register binary keep-masks per relation role (K, 2*F) so masking is pure multiplication.
        keep = torch.ones(n_relations, 2 * n_hist_features, dtype=torch.float32)
        for r_idx, cols in enumerate(rel_cols):
            if len(cols):
                c_t = torch.from_numpy(cols.astype(np.int64))
                keep[r_idx, c_t] = 0.0
                keep[r_idx, n_hist_features + c_t] = 0.0
        self.register_buffer("rel_keep_mask", keep)

        self.heads = nn.ModuleList(
            [nn.Linear(trunk_dim, max(1, cnt)) for cnt in internal_counts]
        )

    def replay_waves(self, block: model_code.TapeBlock, state: torch.Tensor, *, collect_targets: bool):
        """Run strict < t GRU updates on genuine edges and collect pre-event memories."""
        memory = state[block.nodes].reshape(-1, self.hidden)
        row_chunks = []
        mem_chunks = []
        for wave in block.waves:
            rows = wave.targets
            if collect_targets and len(rows):
                paired = memory.reshape(-1, self.relations, self.hidden)[wave.endpoints]
                row_chunks.append(rows)
                mem_chunks.append(paired.flatten(start_dim=1))
            source, dest = memory[wave.virtual[:, 0]], memory[wave.virtual[:, 1]]
            msg = torch.cat(
                (
                    torch.cat((source, dest)),
                    torch.cat((dest, source)),
                    self.clock(wave.age).cos(),
                    wave.action.repeat(2, 1),
                ),
                dim=1,
            )
            aggregated = msg.new_zeros((len(wave.recipients), msg.shape[1]))
            averaged = aggregated.index_add(0, wave.inverse, msg) / wave.counts
            updated = self.update(averaged, memory[wave.recipients])
            memory = memory.index_copy(0, wave.recipients, updated)

        next_state = memory.reshape(-1, self.relations, self.hidden)
        if not collect_targets or not row_chunks:
            return next_state, None, None
        return next_state, torch.cat(row_chunks), torch.cat(mem_chunks)

    def masked_trunk(
        self,
        focal_t: torch.Tensor,
        mem_t: torch.Tensor,
        x_hist_t: torch.Tensor,
        a_hist_t: torch.Tensor,
        mask_rel_id: int,
    ) -> torch.Tensor:
        """Compute hidden readout representation with relation `mask_rel_id` withheld."""
        xa = torch.cat((x_hist_t, a_hist_t), dim=1) * self.rel_keep_mask[mask_rel_id]
        full_in = torch.cat((focal_t, mem_t, xa), dim=1)
        return self.trunk(full_in)

    def predict_traced_logits(
        self,
        focal_r: int,
        focal_t: torch.Tensor,
        mem_t: torch.Tensor,
        x_hist_t: torch.Tensor,
        a_hist_t: torch.Tensor,
        node_ids: torch.Tensor,
        mask_rels: torch.Tensor,
        valid: torch.Tensor,
        *,
        needed_roles: tuple[int, ...],
    ) -> torch.Tensor:
        """Vectorized logits for visited nodes across trees without leaking withheld history."""
        b_r = len(focal_t)
        shape = node_ids.shape
        out_logits = focal_t.new_zeros(shape)
        if not torch.any(valid):
            return out_logits

        head = self.heads[focal_r]
        w_t = head.weight  # (N_int, H)
        b_v = head.bias  # (N_int,)

        # Group masked encodings by withheld relation role.
        role_to_pos = {role: idx for idx, role in enumerate(needed_roles)}
        h_roles = torch.stack(
            [self.masked_trunk(focal_t, mem_t, x_hist_t, a_hist_t, role) for role in needed_roles],
            dim=1,
        )  # (B_r, R_needed, H)

        ev_idx, t_idx, d_idx = torch.nonzero(valid, as_tuple=True)
        n_idx = node_ids[ev_idx, t_idx, d_idx]
        m_rel = mask_rels[ev_idx, t_idx, d_idx]
        if len(needed_roles) == 1:
            h_sel = h_roles[ev_idx, 0]
        else:
            # Map relation id -> index in needed_roles
            mapper = torch.full((self.relations,), -1, dtype=torch.long, device=m_rel.device)
            for r_id, pos in role_to_pos.items():
                mapper[r_id] = pos
            r_pos = mapper[m_rel]
            h_sel = h_roles[ev_idx, r_pos]

        logits_sel = (h_sel * w_t[n_idx]).sum(dim=1) + b_v[n_idx]
        out_logits[ev_idx, t_idx, d_idx] = logits_sel
        return out_logits

    @torch.no_grad()
    def predict_all_internal_probs(
        self,
        focal_r: int,
        focal_t: torch.Tensor,
        mem_t: torch.Tensor,
        x_hist_t: torch.Tensor,
        a_hist_t: torch.Tensor,
        forest: FlatTreeForest,
        needed_roles: tuple[int, ...],
    ) -> np.ndarray:
        """Evaluate sigmoid probabilities at every internal node for S_depth scoring."""
        b_r = len(focal_t)
        n_int = forest.n_internal
        if b_r == 0 or n_int == 0:
            return np.zeros((b_r, n_int), dtype=np.float64)
        head = self.heads[focal_r]
        probs = np.empty((b_r, n_int), dtype=np.float64)
        int_mask_rels = forest.node_mask_rel[forest.internal_nodes]
        for role in needed_roles:
            cols = np.flatnonzero(int_mask_rels == role)
            if not len(cols):
                continue
            h_role = self.masked_trunk(focal_t, mem_t, x_hist_t, a_hist_t, role)
            cols_t = torch.from_numpy(cols)
            logits = h_role @ head.weight[cols_t].T + head.bias[cols_t]
            probs[:, cols] = torch.sigmoid(logits).cpu().numpy()
        return probs


def build_causal_tape(
    events: tuple[np.ndarray, ...],
    cuts: tuple[int, ...],
    n_nodes: int,
    n_relations: int,
    n_actions: int,
    fit_start: int,
    block_size: int = tgn.BLOCK_EDGES,
):
    """Build genuine-only causal TapeBlocks over period boundaries."""
    return model_code.tape(events, cuts, n_nodes, n_relations, n_actions, fit_start, None, block_size)


def fit_and_score_arm(
    arm: str,
    catalog: RelationFeatureCatalog,
    forest: IsolationTreeForest,
    events: tuple[np.ndarray, ...],
    training_blocks,
    scoring_blocks,
    shape: tuple[int, int, int],
    cuts: tuple[int, int, int],
    n_actions: int,
    *,
    lam: float = 0.5,
    epochs: int = 5,
    lr: float = tgn.LEARNING_RATE,
    seed: int = 42,
    out_dir=None,
) -> dict:
    """Train one Isolation Graph arm (R-off or R-on) and score validation events."""
    first, fit_stop, val_stop = cuts
    relations_all = events[1]
    use_cross = arm == "r_on"
    lam_eff = lam if use_cross else 0.0

    # Precompute forest traces for training rows [first:fit_stop] and validation rows [fit_stop:val_stop]
    t_trace0 = perf_counter()
    train_traces = {}
    val_traces = {}
    train_rel = relations_all[first:fit_stop]
    val_rel = relations_all[fit_stop:val_stop]
    for r in range(catalog.n_relations):
        f_r = forest.forests[r]
        tr_idx = first + np.flatnonzero(train_rel == r)
        if len(tr_idx):
            train_traces[r] = (tr_idx, f_r.trace_paths(catalog.raw_values[tr_idx], catalog.available[tr_idx]))
        va_idx = fit_stop + np.flatnonzero(val_rel == r)
        if len(va_idx):
            val_traces[r] = (va_idx, f_r.trace_paths(catalog.raw_values[va_idx], catalog.available[va_idx]))
    trace_seconds = perf_counter() - t_trace0

    # Build lookup from global event row -> local position inside relation trace
    train_pos = np.full(fit_stop - first, -1, dtype=np.int64)
    for r, (tr_idx, _) in train_traces.items():
        train_pos[tr_idx - first] = np.arange(len(tr_idx), dtype=np.int64)

    focal_t_all = torch.from_numpy(catalog.focal_attrs)
    x_hist_all = torch.from_numpy(catalog.norm_values)
    a_hist_all = torch.from_numpy(catalog.avail_float)

    torch.manual_seed(seed)
    internal_counts = tuple(f.n_internal for f in forest.forests)
    net = IsolationGraphTGN(
        catalog.n_relations,
        n_actions,
        catalog.focal_attrs.shape[1],
        catalog.n_features,
        internal_counts,
        catalog.rel_cols,
    )
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)

    all_roles = tuple(range(catalog.n_relations))
    trace_log = []
    fit_start_time = perf_counter()

    for epoch in range(1, epochs + 1):
        ep_start = perf_counter()
        net.train()
        state = torch.zeros(shape, dtype=torch.float32)
        for prefix_blk in training_blocks[0]:
            with torch.no_grad():
                upd, _, _ = net.replay_waves(prefix_blk, state, collect_targets=False)
                state.index_copy_(0, prefix_blk.nodes, upd)

        ord_loss_sum = 0.0
        ord_correct = 0
        ord_total = 0
        r_loss_sum = 0.0
        r_correct = 0
        r_total = 0
        steps = 0

        for block in training_blocks[1]:
            upd, rows_t, mem_t = net.replay_waves(block, state, collect_targets=True)
            if rows_t is None:
                with torch.no_grad():
                    state.index_copy_(0, block.nodes, upd)
                continue

            rows_np = rows_t.numpy()
            rels_np = relations_all[rows_np]
            ord_losses = []
            r_losses = []

            for r in range(catalog.n_relations):
                mask_r = rels_np == r
                if not np.any(mask_r):
                    continue
                sub_rows = rows_np[mask_r]
                local_pos = train_pos[sub_rows - first]
                _, tr_r = train_traces[r]

                sub_rows_t = torch.from_numpy(sub_rows)
                mem_r = mem_t[torch.from_numpy(mask_r)]
                n_id = torch.from_numpy(tr_r.node_ids[local_pos])
                m_rel = torch.from_numpy(tr_r.mask_rels[local_pos])
                v_t = torch.from_numpy(tr_r.valid[local_pos])
                y_t = torch.from_numpy(tr_r.branches[local_pos])
                cross_t = torch.from_numpy(tr_r.is_cross[local_pos])

                needed = all_roles if use_cross else (r,)
                logits_r = net.predict_traced_logits(
                    r,
                    focal_t_all[sub_rows_t],
                    mem_r,
                    x_hist_all[sub_rows_t],
                    a_hist_all[sub_rows_t],
                    n_id,
                    m_rel,
                    v_t,
                    needed_roles=needed,
                )
                ord_mask = v_t & (~cross_t)
                if torch.any(ord_mask):
                    lo = logits_r[ord_mask]
                    yo = y_t[ord_mask]
                    ord_losses.append(F.binary_cross_entropy_with_logits(lo, yo, reduction="none"))
                    with torch.no_grad():
                        ord_correct += int(((lo >= 0) == (yo >= 0.5)).sum().item())
                        ord_total += int(yo.numel())

                if use_cross:
                    r_mask = v_t & cross_t
                    if torch.any(r_mask):
                        lr_vec = logits_r[r_mask]
                        yr_vec = y_t[r_mask]
                        r_losses.append(F.binary_cross_entropy_with_logits(lr_vec, yr_vec, reduction="none"))
                        with torch.no_grad():
                            r_correct += int(((lr_vec >= 0) == (yr_vec >= 0.5)).sum().item())
                            r_total += int(yr_vec.numel())

            if ord_losses or r_losses:
                optimizer.zero_grad(set_to_none=True)
                l_ord = torch.cat(ord_losses).mean() if ord_losses else focal_t_all.new_zeros(())
                l_r = torch.cat(r_losses).mean() if r_losses else focal_t_all.new_zeros(())
                loss = (1.0 - lam_eff) * l_ord + lam_eff * l_r
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                steps += 1
                with torch.no_grad():
                    if ord_losses:
                        c_ord = torch.cat(ord_losses)
                        ord_loss_sum += float(c_ord.sum().item())
                    if r_losses:
                        c_r = torch.cat(r_losses)
                        r_loss_sum += float(c_r.sum().item())

            with torch.no_grad():
                state.index_copy_(0, block.nodes, upd)

        trace_log.append(
            {
                "epoch": epoch,
                "optimizer_steps": steps,
                "ord_nodes": ord_total,
                "ord_bce": ord_loss_sum / max(1, ord_total),
                "ord_acc": ord_correct / max(1, ord_total),
                "r_nodes": r_total,
                "r_bce": r_loss_sum / max(1, r_total) if r_total else None,
                "r_acc": r_correct / max(1, r_total) if r_total else None,
                "seconds": perf_counter() - ep_start,
            }
        )
        print(
            f"  {arm} ep {epoch}/{epochs}: ord_bce={trace_log[-1]['ord_bce']:.4f} "
            f"ord_acc={trace_log[-1]['ord_acc']:.3f}"
            + (
                f" r_bce={trace_log[-1]['r_bce']:.4f} r_acc={trace_log[-1]['r_acc']:.3f}"
                if r_total
                else ""
            )
            + f" ({trace_log[-1]['seconds']:.1f}s)",
            flush=True,
        )

    fit_seconds = perf_counter() - fit_start_time

    # Score validation period strictly < t with train-consistent relation-block withholding.
    score_start = perf_counter()
    net.eval()
    n_val = val_stop - fit_stop
    s_surprise = np.full(n_val, np.nan, dtype=np.float64)
    s_surprise_ord = np.full(n_val, np.nan, dtype=np.float64)
    s_surprise_r = np.full(n_val, np.nan, dtype=np.float64)
    s_depth = np.full(n_val, np.nan, dtype=np.float64)

    val_pos = np.full(n_val, -1, dtype=np.int64)
    for r, (va_idx, _) in val_traces.items():
        val_pos[va_idx - fit_stop] = np.arange(len(va_idx), dtype=np.int64)

    val_ord_bce_sum = 0.0
    val_ord_corr = 0
    val_ord_n = 0
    val_r_bce_sum = 0.0
    val_r_corr = 0
    val_r_n = 0

    with torch.no_grad():
        state = torch.zeros(shape, dtype=torch.float32)
        for period_blocks in scoring_blocks[:-1]:
            for prefix_blk in period_blocks:
                upd, _, _ = net.replay_waves(prefix_blk, state, collect_targets=False)
                state.index_copy_(0, prefix_blk.nodes, upd)

        for block in scoring_blocks[-1]:
            upd, rows_t, mem_t = net.replay_waves(block, state, collect_targets=True)
            state.index_copy_(0, block.nodes, upd)
            if rows_t is None:
                continue
            rows_np = rows_t.numpy()
            rels_np = relations_all[rows_np]
            for r in range(catalog.n_relations):
                mask_r = rels_np == r
                if not np.any(mask_r):
                    continue
                sub_rows = rows_np[mask_r]
                out_ix = sub_rows - fit_stop
                local_pos = val_pos[out_ix]
                _, va_r = val_traces[r]

                sub_rows_t = torch.from_numpy(sub_rows)
                mem_r = mem_t[torch.from_numpy(mask_r)]
                n_id = torch.from_numpy(va_r.node_ids[local_pos])
                m_rel = torch.from_numpy(va_r.mask_rels[local_pos])
                v_np = va_r.valid[local_pos]
                y_np = va_r.branches[local_pos]
                d_np = va_r.depths[local_pos]
                c_np = va_r.is_cross[local_pos]

                needed = all_roles if use_cross else (r,)
                logits_np = net.predict_traced_logits(
                    r,
                    focal_t_all[sub_rows_t],
                    mem_r,
                    x_hist_all[sub_rows_t],
                    a_hist_all[sub_rows_t],
                    n_id,
                    m_rel,
                    torch.from_numpy(v_np),
                    needed_roles=needed,
                ).numpy()

                probs_np = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -30.0, 30.0)))
                p_branch = np.where(y_np >= 0.5, probs_np, 1.0 - probs_np)
                surprise = -np.log(np.clip(p_branch, EPS, 1.0 - EPS))
                w = 1.0 / (d_np + 1.0)

                w_ord = np.where(v_np & (~c_np), w, 0.0)
                w_ord_sum = w_ord.sum(axis=(1, 2))
                s_ord = np.where(w_ord_sum > 0, (w_ord * surprise).sum(axis=(1, 2)) / np.maximum(w_ord_sum, EPS), 0.0)
                s_surprise_ord[out_ix] = s_ord

                # Pretext accuracy/loss diagnostics on validation
                m_o = v_np & (~c_np)
                if np.any(m_o):
                    lo = logits_np[m_o]
                    yo = y_np[m_o]
                    val_ord_corr += int(((lo >= 0) == (yo >= 0.5)).sum())
                    val_ord_n += int(yo.size)
                    val_ord_bce_sum += float(surprise[m_o].sum())

                if use_cross:
                    w_cr = np.where(v_np & c_np, w, 0.0)
                    w_cr_sum = w_cr.sum(axis=(1, 2))
                    has_cr = w_cr_sum > 0
                    s_r = np.where(has_cr, (w_cr * surprise).sum(axis=(1, 2)) / np.maximum(w_cr_sum, EPS), 0.0)
                    s_surprise_r[out_ix] = np.where(has_cr, s_r, np.nan)
                    s_surprise[out_ix] = np.where(has_cr, (1.0 - lam_eff) * s_ord + lam_eff * s_r, s_ord)

                    m_c = v_np & c_np
                    if np.any(m_c):
                        lc = logits_np[m_c]
                        yc = y_np[m_c]
                        val_r_corr += int(((lc >= 0) == (yc >= 0.5)).sum())
                        val_r_n += int(yc.size)
                        val_r_bce_sum += float(surprise[m_c].sum())
                else:
                    s_surprise[out_ix] = s_ord

                # S_depth ablation control: exact E_{p_theta}[h_t(e)]
                probs_internal = net.predict_all_internal_probs(
                    r,
                    focal_t_all[sub_rows_t],
                    mem_r,
                    x_hist_all[sub_rows_t],
                    a_hist_all[sub_rows_t],
                    forest.forests[r],
                    needed,
                )
                s_depth[out_ix] = forest.forests[r].expected_depth_scores(
                    probs_internal, catalog.available[sub_rows]
                )

    score_seconds = perf_counter() - score_start
    if not (np.isfinite(s_surprise).all() and np.isfinite(s_depth).all()):
        raise ValueError(f"Non-finite Isolation Graph scores detected for {arm}")

    details = {
        "arm": arm,
        "seed": seed,
        "epochs": epochs,
        "lambda": lam_eff,
        "trace_seconds": trace_seconds,
        "training_seconds": fit_seconds,
        "scoring_seconds": score_seconds,
        "trace": trace_log,
        "val_pretext": {
            "ord_nodes": val_ord_n,
            "ord_bce": val_ord_bce_sum / max(1, val_ord_n),
            "ord_acc": val_ord_corr / max(1, val_ord_n),
            "r_nodes": val_r_n,
            "r_bce": (val_r_bce_sum / max(1, val_r_n)) if use_cross and val_r_n else None,
            "r_acc": (val_r_corr / max(1, val_r_n)) if use_cross and val_r_n else None,
        },
        "s_surprise_r_available_fraction": float(np.isfinite(s_surprise_r).mean()) if use_cross else 0.0,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "s_surprise.npy", s_surprise, allow_pickle=False)
        np.save(out_dir / "s_surprise_ord.npy", s_surprise_ord, allow_pickle=False)
        if use_cross:
            np.save(out_dir / "s_surprise_r.npy", s_surprise_r, allow_pickle=False)
        np.save(out_dir / "s_depth.npy", s_depth, allow_pickle=False)
        torch.save(net.state_dict(), out_dir / "checkpoint.pt")
        dump(out_dir / "fit.json", details)

    return {
        "s_surprise": s_surprise,
        "s_surprise_ord": s_surprise_ord,
        "s_surprise_r": s_surprise_r if use_cross else None,
        "s_depth": s_depth,
        "details": details,
        "net": net,
    }
