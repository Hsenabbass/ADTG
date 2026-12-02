"""Six label-free validator candidates operating on shared CalibratedEvidence."""

from __future__ import annotations

from abc import ABC, abstractmethod
import logging
from typing import Any, Sequence

import numpy as np
from scipy.special import gammaln
from scipy.stats import chi2, norm
import torch
from torch import nn

from validator_contract import CalibratedEvidence, EvidenceNodeSpec, validate_scores


logger = logging.getLogger(__name__)
LN_10 = float(np.log(10.0))


def _chi2_neg_log10_sf(t_stat: np.ndarray, df: float | np.ndarray) -> np.ndarray:
    """Compute -log10(sf_chi2(t_stat, df)) with asymptotic fallback for extreme tails."""
    t_arr = np.asarray(t_stat, dtype=np.float64)
    df_arr = np.asarray(df, dtype=np.float64)
    log_sf = chi2.logsf(t_arr, df=df_arr)
    bad = ~np.isfinite(log_sf)
    if np.any(bad):
        t_bad = np.maximum(t_arr[bad], 1e-12)
        df_bad = df_arr[bad] if df_arr.ndim > 0 else df_arr
        log_sf[bad] = (
            -0.5 * t_bad
            + (0.5 * df_bad - 1.0) * np.log(0.5 * t_bad)
            - gammaln(0.5 * df_bad)
        )
    return np.maximum(-log_sf / LN_10, 0.0)


def _group_by_availability(avail: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return unique availability masks and per-event group indices."""
    if avail.shape[0] == 0:
        return np.empty((0, avail.shape[1]), dtype=bool), np.empty((0,), dtype=np.int64)
    return np.unique(avail, axis=0, return_inverse=True)


class BaseValidator(ABC):
    """Common interface for all label-free evidence validators."""

    name: str = "base"

    def __init__(self) -> None:
        self._fitted = False
        self.nodes: tuple[EvidenceNodeSpec, ...] | None = None
        self.last_zero_evidence_count: int = 0

    def fit(self, calibrated_train: CalibratedEvidence, seed: int = 42) -> BaseValidator:
        if calibrated_train.n_events == 0:
            raise ValueError(f"Cannot fit {self.name} on empty calibrated_train")
        self.nodes = calibrated_train.nodes
        self._fit_impl(calibrated_train, seed=int(seed))
        self._fitted = True
        return self

    def score(self, calibrated_eval: CalibratedEvidence) -> np.ndarray:
        if not self._fitted or self.nodes is None:
            raise RuntimeError(f"{self.name} must be fitted before calling score()")
        if calibrated_eval.nodes != self.nodes:
            raise ValueError(f"{self.name}: eval nodes do not match fitted train nodes")
        n_events = calibrated_eval.n_events
        if n_events == 0:
            self.last_zero_evidence_count = 0
            return np.empty((0,), dtype=np.float64)
        zero_mask = ~np.any(calibrated_eval.availability, axis=1)
        self.last_zero_evidence_count = int(np.sum(zero_mask))
        if self.last_zero_evidence_count > 0:
            logger.info(
                "%s: %d/%d events have zero available evidence (returning 0.0)",
                self.name,
                self.last_zero_evidence_count,
                n_events,
            )
        raw_scores = self._score_impl(calibrated_eval)
        if self.last_zero_evidence_count > 0:
            raw_scores = np.where(zero_mask, 0.0, raw_scores)
        return validate_scores(raw_scores, n_events)

    @abstractmethod
    def _fit_impl(self, calibrated_train: CalibratedEvidence, seed: int) -> None:
        ...

    @abstractmethod
    def _score_impl(self, calibrated_eval: CalibratedEvidence) -> np.ndarray:
        ...


class CalibratedMeanValidator(BaseValidator):
    """Control 1: Simple additive mean surprisal over available nodes."""

    name = "calibrated_mean"

    def _fit_impl(self, calibrated_train: CalibratedEvidence, seed: int) -> None:
        return None

    def _score_impl(self, calibrated_eval: CalibratedEvidence) -> np.ndarray:
        avail = calibrated_eval.availability
        u_filled = np.where(avail, calibrated_eval.u, 0.0)
        counts = np.sum(avail, axis=1)
        sums = np.sum(u_filled, axis=1)
        return np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)


class FisherValidator(BaseValidator):
    """Control 2: Independence Fisher combiner normalized to -log10 chi2 survival."""

    name = "fisher"

    def _fit_impl(self, calibrated_train: CalibratedEvidence, seed: int) -> None:
        return None

    def _score_impl(self, calibrated_eval: CalibratedEvidence) -> np.ndarray:
        avail = calibrated_eval.availability
        u_filled = np.where(avail, calibrated_eval.u, 0.0)
        counts = np.sum(avail, axis=1)
        t_stat = 2.0 * np.sum(u_filled, axis=1)
        scores = np.zeros(calibrated_eval.n_events, dtype=np.float64)
        pos = counts > 0
        if np.any(pos):
            scores[pos] = _chi2_neg_log10_sf(t_stat[pos], df=2.0 * counts[pos])
        return scores


class FisherBrownValidator(BaseValidator):
    """Flat Dependence Control 1: Brown's covariance-adjusted Fisher combiner."""

    name = "fisher_brown"

    def __init__(self, min_pair_support: int = 30) -> None:
        super().__init__()
        self.min_pair_support = int(min_pair_support)
        self.sigma_u: np.ndarray | None = None

    def _fit_impl(self, calibrated_train: CalibratedEvidence, seed: int) -> None:
        m = calibrated_train.n_nodes
        avail = calibrated_train.availability
        w = np.where(avail, 2.0 * calibrated_train.u, 0.0)

        cov = np.zeros((m, m), dtype=np.float64)
        for i in range(m):
            ai = avail[:, i]
            ni = int(np.sum(ai))
            if ni >= self.min_pair_support:
                var_i = float(np.var(w[ai, i], ddof=1))
                cov[i, i] = var_i if var_i > 1e-6 else 4.0
            else:
                cov[i, i] = 4.0

        for i in range(m):
            for j in range(i + 1, m):
                joint = avail[:, i] & avail[:, j]
                nij = int(np.sum(joint))
                if nij >= self.min_pair_support:
                    wi = w[joint, i]
                    wj = w[joint, j]
                    wi_c = wi - float(np.mean(wi))
                    wj_c = wj - float(np.mean(wj))
                    cij = float(np.dot(wi_c, wj_c) / (nij - 1))
                else:
                    cij = 0.0
                cov[i, j] = cij
                cov[j, i] = cij

        eigvals, eigvecs = np.linalg.eigh(0.5 * (cov + cov.T))
        eigvals = np.maximum(eigvals, 1e-6)
        psd = (eigvecs * eigvals) @ eigvecs.T
        psd = 0.5 * (psd + psd.T)
        psd.setflags(write=False)
        self.sigma_u = psd

    def _score_impl(self, calibrated_eval: CalibratedEvidence) -> np.ndarray:
        assert self.sigma_u is not None
        avail = calibrated_eval.availability
        u_filled = np.where(avail, calibrated_eval.u, 0.0)
        unique_masks, inv = _group_by_availability(avail)
        scores = np.zeros(calibrated_eval.n_events, dtype=np.float64)

        for g_idx, mask in enumerate(unique_masks):
            active_idx = np.flatnonzero(mask)
            k = int(active_idx.size)
            if k == 0:
                continue
            rows = inv == g_idx
            var_t = max(float(self.sigma_u[np.ix_(active_idx, active_idx)].sum()), 1e-6)
            scale_c = var_t / (4.0 * k)
            df_f = (8.0 * k * k) / var_t
            t_stat = 2.0 * np.sum(u_filled[rows][:, active_idx], axis=1)
            scores[rows] = _chi2_neg_log10_sf(t_stat / scale_c, df=df_f)
        return scores


class CauchyCCTValidator(BaseValidator):
    """Flat Dependence Control 2: Cauchy Combination Test (Liu & Xie)."""

    name = "cauchy_cct"

    def _fit_impl(self, calibrated_train: CalibratedEvidence, seed: int) -> None:
        return None

    def _score_impl(self, calibrated_eval: CalibratedEvidence) -> np.ndarray:
        avail = calibrated_eval.availability
        counts = np.sum(avail, axis=1)
        scores = np.zeros(calibrated_eval.n_events, dtype=np.float64)
        pos = counts > 0
        if not np.any(pos):
            return scores

        p_safe = np.where(avail, calibrated_eval.p_shrunk, 0.5)
        p_safe = np.clip(p_safe, 1e-300, 1.0 - 1e-12)
        t_terms = np.where(
            avail,
            np.where(p_safe < 1e-15, 1.0 / (np.pi * p_safe), np.tan((0.5 - p_safe) * np.pi)),
            0.0,
        )
        t_cct = np.sum(t_terms[pos], axis=1) / counts[pos]

        out = np.empty_like(t_cct)
        huge = t_cct > 1e12
        mid_pos = (~huge) & (t_cct > 0.0)
        non_pos = t_cct <= 0.0

        if np.any(huge):
            out[huge] = (np.log(np.pi) + np.log(t_cct[huge])) / LN_10
        if np.any(mid_pos):
            p_tail = np.arctan(1.0 / t_cct[mid_pos]) / np.pi
            out[mid_pos] = -np.log10(np.maximum(p_tail, 1e-300))
        if np.any(non_pos):
            p_tail = 0.5 - np.arctan(t_cct[non_pos]) / np.pi
            out[non_pos] = -np.log10(np.clip(p_tail, 1e-300, 1.0))

        scores[pos] = np.maximum(out, 0.0)
        return scores


class _MaskedAENet(nn.Module):
    def __init__(self, n_nodes: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * n_nodes, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, n_nodes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MaskedAutoencoderValidator(BaseValidator):
    """Flat Learned Combiner: Deterministic masked AE with ECDF tail normalization."""

    name = "masked_autoencoder"

    def __init__(
        self,
        max_epochs: int = 35,
        batch_size: int = 512,
        lr: float = 1e-2,
        weight_decay: float = 1e-4,
        mask_prob: float = 0.25,
        patience: int = 6,
        min_bucket_support: int = 30,
        hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.max_epochs = int(max_epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.mask_prob = float(mask_prob)
        self.patience = int(patience)
        self.min_bucket_support = int(min_bucket_support)
        self.hidden_dim = None if hidden_dim is None else int(hidden_dim)
        self.best_val_loss: float = float("nan")
        self._model: _MaskedAENet | None = None
        self._ecdf_rel_k: dict[tuple[int, int], tuple[np.ndarray, float]] = {}
        self._ecdf_rel: dict[int, tuple[np.ndarray, float]] = {}
        self._ecdf_global: tuple[np.ndarray, float] | None = None

    @staticmethod
    def _make_ecdf_entry(vals: np.ndarray) -> tuple[np.ndarray, float]:
        arr = np.sort(vals)
        arr.setflags(write=False)
        iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
        std = float(np.std(arr))
        s_tail = max(iqr, std, 1e-6)
        return arr, s_tail

    @staticmethod
    def _reconstruction_error(z_true: np.ndarray, z_hat: np.ndarray, avail: np.ndarray) -> np.ndarray:
        counts = np.sum(avail, axis=1)
        pos = counts > 0
        out = np.zeros(z_true.shape[0], dtype=np.float64)
        if not np.any(pos):
            return out
        diff = np.where(avail, z_true - z_hat, 0.0)
        z_act = np.where(avail, z_true, 0.0)
        # Emphasize positive (anomalous) residuals while staying strictly monotonic across z.
        soft_d = np.logaddexp(0.0, diff)
        soft_z = np.logaddexp(0.0, z_act)
        per_node = np.where(avail, soft_d * soft_d + 0.25 * soft_z, 0.0)
        out[pos] = np.sum(per_node[pos], axis=1) / counts[pos]
        return out

    def _fit_impl(self, calibrated_train: CalibratedEvidence, seed: int) -> None:
        torch.manual_seed(seed)
        np_rng = np.random.default_rng(seed)
        torch.set_num_threads(1)

        m = calibrated_train.n_nodes
        avail = calibrated_train.availability
        z_filled = np.where(avail, calibrated_train.z, 0.0).astype(np.float32)
        avail_f = avail.astype(np.float32)

        valid_rows = np.any(avail, axis=1)
        z_valid = z_filled[valid_rows]
        a_valid = avail_f[valid_rows]
        n_valid = z_valid.shape[0]
        if n_valid == 0:
            raise ValueError("masked_autoencoder: no train rows with >= 1 available clue")

        # Chronological unlabeled split: 85% fit, 15% early-stopping validation.
        split_idx = max(1, int(0.85 * n_valid))
        if split_idx >= n_valid:
            fit_z, fit_a = z_valid, a_valid
            val_z, val_a = z_valid, a_valid
        else:
            fit_z, fit_a = z_valid[:split_idx], a_valid[:split_idx]
            val_z, val_a = z_valid[split_idx:], a_valid[split_idx:]

        hidden_dim = (
            self.hidden_dim
            if self.hidden_dim is not None
            else (max(1, min(m - 1, 8)) if m >= 2 else 1)
        )
        model = _MaskedAENet(n_nodes=m, hidden_dim=hidden_dim)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        val_inputs = torch.from_numpy(np.column_stack((val_z, val_a)))
        val_targets = torch.from_numpy(val_z)
        val_mask = torch.from_numpy(val_a)

        best_val = float("inf")
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        no_improve = 0
        n_fit = fit_z.shape[0]
        x_buf = torch.empty((min(self.batch_size, n_fit), 2 * m), dtype=torch.float32)

        for _epoch in range(self.max_epochs):
            model.train()
            perm = np_rng.permutation(n_fit)
            for lo in range(0, n_fit, self.batch_size):
                idx = perm[lo : lo + self.batch_size]
                bs = idx.size
                zb = fit_z[idx]
                ab = fit_a[idx]
                if m >= 2:
                    drop = (np_rng.random(zb.shape) < self.mask_prob) & (ab > 0.5)
                    ab_in = np.where(drop, 0.0, ab).astype(np.float32)
                    zb_in = np.where(drop, 0.0, zb).astype(np.float32)
                else:
                    ab_in = ab
                    zb_in = (zb + np_rng.normal(0.0, 0.15, size=zb.shape)).astype(np.float32)

                x_slice = x_buf[:bs]
                x_slice[:, :m].copy_(torch.from_numpy(zb_in))
                x_slice[:, m:].copy_(torch.from_numpy(ab_in))
                y_true = torch.from_numpy(zb)
                y_mask = torch.from_numpy(ab)

                optimizer.zero_grad(set_to_none=True)
                y_hat = model(x_slice)
                sq = ((y_hat - y_true) ** 2) * y_mask
                loss = sq.sum() / torch.clamp(y_mask.sum(), min=1.0)
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                v_sq_sum = 0.0
                v_mask_sum = 0.0
                for vlo in range(0, val_inputs.shape[0], 65_536):
                    vhi = min(vlo + 65_536, val_inputs.shape[0])
                    vh = model(val_inputs[vlo:vhi])
                    vm = val_mask[vlo:vhi]
                    v_sq_sum += float((((vh - val_targets[vlo:vhi]) ** 2) * vm).sum().item())
                    v_mask_sum += float(vm.sum().item())
                v_loss = v_sq_sum / max(v_mask_sum, 1.0)

            if v_loss < best_val - 1e-6:
                best_val = v_loss
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    break

        model.load_state_dict(best_state)
        model.eval()
        self._model = model
        self.best_val_loss = float(best_val)

        # Fit train ECDFs of reconstruction error for subset-fair tail normalization.
        train_errs = self._predict_errors(calibrated_train)
        counts = np.sum(avail, axis=1)
        rel_ids = calibrated_train.relation_id
        pos = counts > 0

        self._ecdf_global = self._make_ecdf_entry(train_errs[pos])

        self._ecdf_rel = {}
        self._ecdf_rel_k = {}
        for r_val in np.unique(rel_ids[pos]):
            r = int(r_val)
            rmask = pos & (rel_ids == r)
            if int(np.sum(rmask)) >= self.min_bucket_support:
                self._ecdf_rel[r] = self._make_ecdf_entry(train_errs[rmask])
            for k_val in np.unique(counts[rmask]):
                k = int(k_val)
                kmask = rmask & (counts == k)
                if int(np.sum(kmask)) >= self.min_bucket_support:
                    self._ecdf_rel_k[(r, k)] = self._make_ecdf_entry(train_errs[kmask])

    def _predict_errors(self, calibrated: CalibratedEvidence) -> np.ndarray:
        assert self._model is not None
        avail = calibrated.availability
        n = calibrated.n_events
        m = calibrated.n_nodes
        z_hat = np.empty((n, m), dtype=np.float64)
        self._model.eval()
        chunk = 65_536
        with torch.no_grad():
            for lo in range(0, n, chunk):
                hi = min(lo + chunk, n)
                av_c = avail[lo:hi]
                zf_c = np.where(av_c, calibrated.z[lo:hi], 0.0).astype(np.float32)
                af_c = av_c.astype(np.float32)
                x_in = torch.from_numpy(np.column_stack((zf_c, af_c)))
                z_hat[lo:hi] = self._model(x_in).numpy().astype(np.float64)
        return self._reconstruction_error(
            np.where(avail, calibrated.z, 0.0), z_hat, avail
        )

    def _score_impl(self, calibrated_eval: CalibratedEvidence) -> np.ndarray:
        assert self._ecdf_global is not None
        errs = self._predict_errors(calibrated_eval)
        avail = calibrated_eval.availability
        counts = np.sum(avail, axis=1)
        rel_ids = calibrated_eval.relation_id
        scores = np.zeros(calibrated_eval.n_events, dtype=np.float64)

        for r_val in np.unique(rel_ids):
            r = int(r_val)
            rmask = (rel_ids == r) & (counts > 0)
            if not np.any(rmask):
                continue
            for k_val in np.unique(counts[rmask]):
                k = int(k_val)
                rows = rmask & (counts == k)
                ref, s_tail = self._ecdf_rel_k.get(
                    (r, k), self._ecdf_rel.get(r, self._ecdf_global)
                )
                row_errs = errs[rows]
                idx = np.searchsorted(ref, row_errs, side="left")
                p_hat = (1.0 + (ref.size - idx)) / (1.0 + ref.size)
                base_scores = np.maximum(-np.log10(p_hat), 0.0)
                above = row_errs > ref[-1]
                if np.any(above):
                    ceil_score = -np.log10(1.0 / (1.0 + ref.size))
                    base_scores[above] = ceil_score + np.log1p((row_errs[above] - ref[-1]) / s_tail) / LN_10
                scores[rows] = base_scores
        return scores


class ChowLiuGraphValidator(BaseValidator):
    """Core Graph Validator: One-sided Gaussian-copula Chow-Liu tree with exact marginalization."""

    name = "chow_liu_graph"

    def __init__(
        self,
        rho_max: float = 0.995,
        pair_shrinkage_tau: float = 5.0,
        min_pair_support: int = 30,
        mi_threshold: float = 0.005,
    ) -> None:
        super().__init__()
        self.rho_max = float(rho_max)
        self.pair_shrinkage_tau = float(pair_shrinkage_tau)
        self.min_pair_support = int(min_pair_support)
        self.mi_threshold = float(mi_threshold)

        self.corr_matrix: np.ndarray | None = None
        self.mi_matrix: np.ndarray | None = None
        self.parent: np.ndarray | None = None
        self.parent_rho: np.ndarray | None = None
        self.roots: tuple[int, ...] = ()
        self.adj: dict[int, list[tuple[int, float]]] = {}
        self.learned_edges: list[tuple[str, str, float, float]] = []

    def _fit_impl(self, calibrated_train: CalibratedEvidence, seed: int) -> None:
        assert self.nodes is not None
        m = calibrated_train.n_nodes
        avail = calibrated_train.availability
        z = np.where(avail, calibrated_train.z, 0.0)

        corr = np.eye(m, dtype=np.float64)
        mi = np.zeros((m, m), dtype=np.float64)
        edges: list[tuple[float, str, str, int, int, float]] = []

        for i in range(m):
            for j in range(i + 1, m):
                joint = avail[:, i] & avail[:, j]
                nij = int(np.sum(joint))
                rho_ij = 0.0
                if nij >= self.min_pair_support:
                    zi = z[joint, i]
                    zj = z[joint, j]
                    zi_c = zi - float(np.mean(zi))
                    zj_c = zj - float(np.mean(zj))
                    denom = float(np.sqrt(np.dot(zi_c, zi_c) * np.dot(zj_c, zj_c)))
                    if denom > 1e-12:
                        r_ij = float(np.dot(zi_c, zj_c) / denom)
                        rho_ij = float(
                            np.clip(
                                (nij / (nij + self.pair_shrinkage_tau)) * r_ij,
                                -self.rho_max,
                                self.rho_max,
                            )
                        )
                mi_ij = -0.5 * float(np.log(1.0 - rho_ij * rho_ij)) if abs(rho_ij) > 0.0 else 0.0
                if mi_ij < self.mi_threshold:
                    rho_ij = 0.0
                    mi_ij = 0.0
                corr[i, j] = corr[j, i] = rho_ij
                mi[i, j] = mi[j, i] = mi_ij
                if mi_ij > 0.0:
                    id_a, id_b = self.nodes[i].evidence_id, self.nodes[j].evidence_id
                    lo_id, hi_id = (id_a, id_b) if id_a <= id_b else (id_b, id_a)
                    edges.append((-mi_ij, lo_id, hi_id, i, j, rho_ij))

        edges.sort()
        uf = list(range(m))

        def find(x: int) -> int:
            while uf[x] != x:
                uf[x] = uf[uf[x]]
                x = uf[x]
            return x

        adj: dict[int, list[tuple[int, float]]] = {i: [] for i in range(m)}
        learned: list[tuple[str, str, float, float]] = []
        incident_mi = np.zeros(m, dtype=np.float64)

        for neg_mi, _lo, _hi, i, j, rho_ij in edges:
            ri, rj = find(i), find(j)
            if ri != rj:
                uf[rj] = ri
                mi_val = -neg_mi
                adj[i].append((j, rho_ij))
                adj[j].append((i, rho_ij))
                incident_mi[i] += mi_val
                incident_mi[j] += mi_val
                id_i, id_j = self.nodes[i].evidence_id, self.nodes[j].evidence_id
                if id_i <= id_j:
                    learned.append((id_i, id_j, rho_ij, mi_val))
                else:
                    learned.append((id_j, id_i, rho_ij, mi_val))

        # Connected components and canonical root per component.
        comp_members: dict[int, list[int]] = {}
        for i in range(m):
            comp_members.setdefault(find(i), []).append(i)

        roots: list[int] = []
        for members in comp_members.values():
            best_root = min(
                members,
                key=lambda idx: (-round(float(incident_mi[idx]), 12), self.nodes[idx].evidence_id),
            )
            roots.append(best_root)
        roots.sort(key=lambda idx: self.nodes[idx].evidence_id)

        parent, parent_rho = self._orient_forest(m, adj, roots)
        corr.setflags(write=False)
        mi.setflags(write=False)
        parent.setflags(write=False)
        parent_rho.setflags(write=False)

        self.corr_matrix = corr
        self.mi_matrix = mi
        self.adj = adj
        self.learned_edges = learned
        self.roots = tuple(roots)
        self.parent = parent
        self.parent_rho = parent_rho

    @staticmethod
    def _orient_forest(
        n_nodes: int, adj: dict[int, list[tuple[int, float]]], roots: Sequence[int]
    ) -> tuple[np.ndarray, np.ndarray]:
        parent = np.full(n_nodes, -1, dtype=np.int64)
        parent_rho = np.zeros(n_nodes, dtype=np.float64)
        visited = [False] * n_nodes
        for r in roots:
            if visited[r]:
                continue
            stack = [r]
            visited[r] = True
            while stack:
                u = stack.pop()
                for v, rho_uv in adj[u]:
                    if not visited[v]:
                        visited[v] = True
                        parent[v] = u
                        parent_rho[v] = rho_uv
                        stack.append(v)
        return parent, parent_rho

    def inspect_graph(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of learned Chow-Liu edges and roots."""
        if not self._fitted or self.nodes is None:
            raise RuntimeError("ChowLiuGraphValidator must be fitted before inspect_graph()")
        return {
            "roots": [self.nodes[r].evidence_id for r in self.roots],
            "n_edges": len(self.learned_edges),
            "edges": [
                {
                    "u": u,
                    "v": v,
                    "rho": round(float(rho), 6),
                    "mi": round(float(mi), 6),
                }
                for u, v, rho, mi in self.learned_edges
            ],
        }

    def induced_tree_for_mask(
        self, avail_mask: np.ndarray, roots_override: Sequence[int] | None = None
    ) -> list[tuple[int, int, float]]:
        """Return [(node, nearest_active_ancestor_or_-1, path_rho), ...] for active nodes."""
        if not self._fitted or self.nodes is None:
            raise RuntimeError("ChowLiuGraphValidator must be fitted first")
        m = len(self.nodes)
        full_roots = tuple(self.roots if roots_override is None else roots_override)

        # Map each connected component to its canonical full-tree root and BFS order.
        visited = [False] * m
        induced: list[tuple[int, int, float]] = []

        for r_full in (*full_roots, *range(m)):
            if visited[r_full]:
                continue
            comp_order: list[int] = []
            queue = [r_full]
            visited[r_full] = True
            head = 0
            while head < len(queue):
                u = queue[head]
                head += 1
                comp_order.append(u)
                for v, _ in self.adj[u]:
                    if not visited[v]:
                        visited[v] = True
                        queue.append(v)

            active_in_comp = [u for u in comp_order if avail_mask[u]]
            if not active_in_comp:
                continue

            # Nearest active node to the full-tree root becomes the active root of this component.
            r_act = active_in_comp[0]
            comp_vis = {r_act}
            anc = {r_act: -1}
            path_rho = {r_act: 0.0}
            stack = [r_act]
            while stack:
                u = stack.pop()
                base_anc = u if avail_mask[u] else anc[u]
                base_rho = 1.0 if avail_mask[u] else path_rho[u]
                for v, rho_uv in self.adj[u]:
                    if v not in comp_vis:
                        comp_vis.add(v)
                        anc[v] = base_anc
                        path_rho[v] = base_rho * rho_uv
                        stack.append(v)

            for u in sorted(active_in_comp):
                a = anc[u]
                r_val = float(np.clip(path_rho[u], -self.rho_max, self.rho_max)) if a != -1 else 0.0
                induced.append((int(u), int(a), r_val))

        induced.sort(key=lambda item: item[0])
        return induced

    def _score_with_roots(
        self, calibrated_eval: CalibratedEvidence, roots_override: Sequence[int] | None
    ) -> np.ndarray:
        avail = calibrated_eval.availability
        u_vals = calibrated_eval.u
        z_vals = calibrated_eval.z
        unique_masks, inv = _group_by_availability(avail)
        scores = np.zeros(calibrated_eval.n_events, dtype=np.float64)

        for g_idx, mask in enumerate(unique_masks):
            induced = self.induced_tree_for_mask(mask, roots_override=roots_override)
            k = len(induced)
            if k == 0:
                continue
            rows = inv == g_idx
            t_tree = np.zeros(int(np.sum(rows)), dtype=np.float64)
            for node, anc, rho_aj in induced:
                if anc == -1:
                    t_tree += 2.0 * u_vals[rows, node]
                else:
                    z_cond = (z_vals[rows, node] - rho_aj * z_vals[rows, anc]) / np.sqrt(
                        1.0 - rho_aj * rho_aj
                    )
                    t_tree += -2.0 * norm.logsf(z_cond)
            scores[rows] = _chi2_neg_log10_sf(t_tree, df=2.0 * k)
        return scores

    def _score_impl(self, calibrated_eval: CalibratedEvidence) -> np.ndarray:
        return self._score_with_roots(calibrated_eval, roots_override=None)

    def score_with_roots(
        self, calibrated_eval: CalibratedEvidence, root_evidence_ids: Sequence[str]
    ) -> np.ndarray:
        """Score eval events using explicit component roots (for root-sensitivity checks)."""
        if not self._fitted or self.nodes is None:
            raise RuntimeError("ChowLiuGraphValidator must be fitted first")
        id_to_idx = {n.evidence_id: i for i, n in enumerate(self.nodes)}
        root_indices = [id_to_idx[eid] for eid in root_evidence_ids]
        zero_mask = ~np.any(calibrated_eval.availability, axis=1)
        raw_scores = self._score_with_roots(calibrated_eval, roots_override=root_indices)
        if np.any(zero_mask):
            raw_scores = np.where(zero_mask, 0.0, raw_scores)
        return validate_scores(raw_scores, calibrated_eval.n_events)


class ChowLiuSymmetricValidator(ChowLiuGraphValidator):
    """Root-symmetric Chow-Liu validator averaging Rosenblatt statistics over all active roots."""

    name = "chow_liu_sym"

    def __init__(
        self,
        rho_max: float = 0.995,
        pair_shrinkage_tau: float = 5.0,
        min_pair_support: int = 30,
        mi_threshold: float = 0.005,
        per_relation: bool = False,
        min_relation_events: int = 100,
    ) -> None:
        super().__init__(
            rho_max=rho_max,
            pair_shrinkage_tau=pair_shrinkage_tau,
            min_pair_support=min_pair_support,
            mi_threshold=mi_threshold,
        )
        self.per_relation = bool(per_relation)
        self.min_relation_events = int(min_relation_events)
        self._per_rel_models: dict[int, ChowLiuSymmetricValidator] = {}

    def _fit_impl(self, calibrated_train: CalibratedEvidence, seed: int) -> None:
        super()._fit_impl(calibrated_train, seed=seed)
        self._per_rel_models = {}
        if not self.per_relation:
            return

        for r_val in np.unique(calibrated_train.relation_id):
            r = int(r_val)
            rmask = calibrated_train.relation_id == r
            if int(np.sum(rmask)) < self.min_relation_events:
                continue
            sub_cal = CalibratedEvidence(
                nodes=calibrated_train.nodes,
                event_idx=calibrated_train.event_idx[rmask],
                timestamp=calibrated_train.timestamp[rmask],
                relation_id=calibrated_train.relation_id[rmask],
                availability=calibrated_train.availability[rmask],
                p_raw=calibrated_train.p_raw[rmask],
                p_shrunk=calibrated_train.p_shrunk[rmask],
                u=calibrated_train.u[rmask],
                z=calibrated_train.z[rmask],
                m0=calibrated_train.m0,
                diagnostics=calibrated_train.diagnostics,
            )
            sub_model = ChowLiuSymmetricValidator(
                rho_max=self.rho_max,
                pair_shrinkage_tau=self.pair_shrinkage_tau,
                min_pair_support=self.min_pair_support,
                mi_threshold=self.mi_threshold,
                per_relation=False,
            )
            sub_model.fit(sub_cal, seed=seed)
            self._per_rel_models[r] = sub_model

    def _symmetric_plan_for_mask(
        self, avail_mask: np.ndarray
    ) -> tuple[list[tuple[int, float]], list[tuple[int, int, float, float]]]:
        """Return (root_weights, edge_weights) for exact root-averaged Rosenblatt scoring."""
        assert self.nodes is not None
        m = len(self.nodes)
        visited = [False] * m
        root_weights: list[tuple[int, float]] = []
        edge_acc: dict[tuple[int, int, float], tuple[float, float]] = {}

        for start in range(m):
            if visited[start]:
                continue
            comp: list[int] = []
            queue = [start]
            visited[start] = True
            head = 0
            while head < len(queue):
                u = queue[head]
                head += 1
                comp.append(u)
                for v, _ in self.adj[u]:
                    if not visited[v]:
                        visited[v] = True
                        queue.append(v)

            active = [u for u in comp if avail_mask[u]]
            k_c = len(active)
            if k_c == 0:
                continue
            if k_c == 1:
                root_weights.append((active[0], 1.0))
                continue

            w = 1.0 / float(k_c)
            for r_act in active:
                root_weights.append((r_act, w))
                comp_vis = {r_act}
                anc = {r_act: -1}
                path_rho = {r_act: 0.0}
                stack = [r_act]
                while stack:
                    u = stack.pop()
                    base_anc = u if avail_mask[u] else anc[u]
                    base_rho = 1.0 if avail_mask[u] else path_rho[u]
                    for v, rho_uv in self.adj[u]:
                        if v not in comp_vis:
                            comp_vis.add(v)
                            anc[v] = base_anc
                            path_rho[v] = base_rho * rho_uv
                            stack.append(v)
                for j in active:
                    if j == r_act:
                        continue
                    a = anc[j]
                    rho_ja = float(np.clip(path_rho[j], -self.rho_max, self.rho_max))
                    key = (j, a, round(rho_ja, 12))
                    if key in edge_acc:
                        prev_w, exact_rho = edge_acc[key]
                        edge_acc[key] = (prev_w + w, exact_rho)
                    else:
                        edge_acc[key] = (w, rho_ja)

        edge_weights = [
            (j, a, exact_rho, total_w)
            for (j, a, _), (total_w, exact_rho) in sorted(edge_acc.items())
        ]
        return root_weights, edge_weights

    def _score_single_forest(self, calibrated_eval: CalibratedEvidence) -> np.ndarray:
        avail = calibrated_eval.availability
        u_vals = calibrated_eval.u
        z_vals = calibrated_eval.z
        unique_masks, inv = _group_by_availability(avail)
        scores = np.zeros(calibrated_eval.n_events, dtype=np.float64)

        for g_idx, mask in enumerate(unique_masks):
            k = int(np.sum(mask))
            if k == 0:
                continue
            rows = inv == g_idx
            root_weights, edge_weights = self._symmetric_plan_for_mask(mask)
            t_sym = np.zeros(int(np.sum(rows)), dtype=np.float64)
            for r_node, w in root_weights:
                t_sym += w * 2.0 * u_vals[rows, r_node]
            for j, a, rho_ja, w in edge_weights:
                z_cond = (z_vals[rows, j] - rho_ja * z_vals[rows, a]) / np.sqrt(1.0 - rho_ja * rho_ja)
                t_sym += w * (-2.0 * norm.logsf(z_cond))
            scores[rows] = _chi2_neg_log10_sf(t_sym, df=2.0 * k)
        return scores

    def _score_impl(self, calibrated_eval: CalibratedEvidence) -> np.ndarray:
        if not self.per_relation or not self._per_rel_models:
            return self._score_single_forest(calibrated_eval)

        scores = np.zeros(calibrated_eval.n_events, dtype=np.float64)
        rel_ids = calibrated_eval.relation_id
        for r_val in np.unique(rel_ids):
            r = int(r_val)
            rmask = rel_ids == r
            model = self._per_rel_models.get(r)
            if model is None:
                sub_cal = CalibratedEvidence(
                    nodes=calibrated_eval.nodes,
                    event_idx=calibrated_eval.event_idx[rmask],
                    timestamp=calibrated_eval.timestamp[rmask],
                    relation_id=calibrated_eval.relation_id[rmask],
                    availability=calibrated_eval.availability[rmask],
                    p_raw=calibrated_eval.p_raw[rmask],
                    p_shrunk=calibrated_eval.p_shrunk[rmask],
                    u=calibrated_eval.u[rmask],
                    z=calibrated_eval.z[rmask],
                    m0=calibrated_eval.m0,
                    diagnostics=calibrated_eval.diagnostics,
                )
                scores[rmask] = self._score_single_forest(sub_cal)
            else:
                sub_cal = CalibratedEvidence(
                    nodes=calibrated_eval.nodes,
                    event_idx=calibrated_eval.event_idx[rmask],
                    timestamp=calibrated_eval.timestamp[rmask],
                    relation_id=calibrated_eval.relation_id[rmask],
                    availability=calibrated_eval.availability[rmask],
                    p_raw=calibrated_eval.p_raw[rmask],
                    p_shrunk=calibrated_eval.p_shrunk[rmask],
                    u=calibrated_eval.u[rmask],
                    z=calibrated_eval.z[rmask],
                    m0=calibrated_eval.m0,
                    diagnostics=calibrated_eval.diagnostics,
                )
                scores[rmask] = model._score_single_forest(sub_cal)
        return scores

    def score_with_roots(
        self, calibrated_eval: CalibratedEvidence, root_evidence_ids: Sequence[str]
    ) -> np.ndarray:
        """Symmetric validator is strictly root-order invariant."""
        return self.score(calibrated_eval)

    def inspect_graph(self) -> dict[str, Any]:
        base = super().inspect_graph()
        if not self.per_relation:
            return base
        return {
            "global": base,
            "per_relation": {
                str(r): model.inspect_graph()
                for r, model in sorted(self._per_rel_models.items())
            },
        }


class ChowLiuSymmetricPerRelValidator(ChowLiuSymmetricValidator):
    """Per-relation root-symmetric Chow-Liu validator."""

    name = "chow_liu_sym_per_rel"

    def __init__(
        self,
        rho_max: float = 0.995,
        pair_shrinkage_tau: float = 5.0,
        min_pair_support: int = 30,
        mi_threshold: float = 0.005,
        min_relation_events: int = 100,
    ) -> None:
        super().__init__(
            rho_max=rho_max,
            pair_shrinkage_tau=pair_shrinkage_tau,
            min_pair_support=min_pair_support,
            mi_threshold=mi_threshold,
            per_relation=True,
            min_relation_events=min_relation_events,
        )


VALIDATOR_REGISTRY: dict[str, type[BaseValidator]] = {
    "calibrated_mean": CalibratedMeanValidator,
    "fisher": FisherValidator,
    "fisher_brown": FisherBrownValidator,
    "cauchy_cct": CauchyCCTValidator,
    "masked_autoencoder": MaskedAutoencoderValidator,
    "chow_liu_graph": ChowLiuGraphValidator,
    "chow_liu_sym": ChowLiuSymmetricValidator,
    "chow_liu_sym_per_rel": ChowLiuSymmetricPerRelValidator,
}
