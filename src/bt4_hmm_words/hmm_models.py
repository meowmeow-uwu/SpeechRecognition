"""Guarded Left-to-Right (Bakis) GaussianHMM and GMMHMM models for BT4."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from hmmlearn.base import BaseHMM
from hmmlearn.hmm import GMMHMM, GaussianHMM
from sklearn.cluster import KMeans


class SequenceGuardError(ValueError):
    """Raised when training sequences are shorter than the requested HMM state count."""


def _guard_transitions(model: BaseHMM, prev_start: np.ndarray, prev_trans: np.ndarray) -> None:
    if not np.isfinite(model.startprob_).all() or model.startprob_.sum() <= 0:
        model.startprob_ = prev_start
    else:
        model.startprob_ = model.startprob_ / model.startprob_.sum()

    for i in range(model.n_components):
        row = model.transmat_[i]
        if not np.isfinite(row).all() or row.sum() <= 0:
            model.transmat_[i] = prev_trans[i]
        else:
            model.transmat_[i] = row / row.sum()

    if prev_trans[-1, -1] == 1.0 and prev_trans[-1, :-1].sum() == 0.0:
        model.transmat_[-1, :] = 0.0
        model.transmat_[-1, -1] = 1.0


class SafeGaussianHMM(GaussianHMM):
    """GaussianHMM subclass with starved-state and diagonal variance-floor guards."""

    def _do_mstep(self, stats: dict[str, Any]) -> None:
        prev_start = self.startprob_.copy()
        prev_trans = self.transmat_.copy()
        prev_means = self.means_.copy()
        prev_covars = self._covars_.copy()

        BaseHMM._do_mstep(self, stats)
        _guard_transitions(self, prev_start, prev_trans)

        denom = stats["post"][:, None]
        if "m" in self.params:
            m_d = self.means_weight + denom
            valid_m = m_d[:, 0] > 1e-12
            new_means = prev_means.copy()
            if valid_m.any():
                cand = (self.means_weight * self.means_prior + stats["obs"])[valid_m] / m_d[valid_m]
                finite = np.isfinite(cand).all(axis=1)
                idx = np.where(valid_m)[0][finite]
                new_means[idx] = cand[finite]
            self.means_ = new_means

        if "c" in self.params and self.covariance_type == "diag":
            meandiff = self.means_ - self.means_prior
            c_n = (
                self.means_weight * (meandiff ** 2)
                + stats["obs**2"]
                - 2.0 * self.means_ * stats["obs"]
                + (self.means_ ** 2) * denom
            )
            c_d = max(self.covars_weight - 1, 0) + denom
            valid_c = denom[:, 0] > 1e-12
            new_cov = prev_covars.copy()
            if valid_c.any():
                cand = (self.covars_prior + c_n)[valid_c] / np.maximum(c_d[valid_c], 1e-5)
                bad = ~np.isfinite(cand)
                if bad.any():
                    cand[bad] = prev_covars[valid_c][bad]
                new_cov[valid_c] = cand
            self._covars_ = np.maximum(new_cov, self.min_covar)
        elif "c" in self.params:
            GaussianHMM._do_mstep(self, stats)


class SafeGMMHMM(GMMHMM):
    """GMMHMM subclass with empty-mixture, starved-state, and min_covar guards."""

    def _init(self, X: np.ndarray, lengths: Sequence[int] | None = None) -> None:
        if not self.init_params:
            BaseHMM._init(self, X, lengths)
            self._init_covar_priors()
            self._fix_priors_shape()
        else:
            super()._init(X, lengths)

    def _do_mstep(self, stats: dict[str, Any]) -> None:
        prev_start = self.startprob_.copy()
        prev_trans = self.transmat_.copy()
        prev_w = self.weights_.copy()
        prev_m = self.means_.copy()
        prev_c = self.covars_.copy()

        BaseHMM._do_mstep(self, stats)
        _guard_transitions(self, prev_start, prev_trans)

        if "w" in self.params:
            alphas_minus_one = self.weights_prior - 1
            w_n = np.maximum(stats["post_mix_sum"] + alphas_minus_one, 0.0)
            w_d = w_n.sum(axis=1, keepdims=True)
            new_w = prev_w.copy()
            for i in range(self.n_components):
                if np.isfinite(w_d[i, 0]) and w_d[i, 0] > 1e-12 and np.isfinite(w_n[i]).all():
                    new_w[i] = w_n[i] / w_d[i, 0]
            self.weights_ = new_w

        if "m" in self.params:
            m_n = stats["m_n"]
            m_d = stats["post_mix_sum"] + self.means_weight
            active = (m_d > 1e-12) & (self.weights_ > 0)
            new_m = prev_m.copy()
            if active.any():
                cand = m_n[active] / m_d[active][:, None]
                finite = np.isfinite(cand).all(axis=1)
                rows_idx, mix_idx = np.where(active)
                new_m[rows_idx[finite], mix_idx[finite]] = cand[finite]
            self.means_ = new_m

        if "c" in self.params and self.covariance_type == "diag":
            lambdas, mus = self.means_weight, self.means_prior
            centered_means = self.means_ - mus
            alphas = self.covars_prior
            betas = self.covars_weight
            c_n = lambdas[:, :, None] * (centered_means ** 2) + 2 * betas + stats["c_n"]
            c_d = stats["post_mix_sum"][:, :, None] + 1 + 2 * (alphas + 1)
            active = (c_d > 1e-12) & (self.weights_[:, :, None] > 0)
            new_c = prev_c.copy()
            if active.any():
                cand = c_n[active] / c_d[active]
                bad = ~np.isfinite(cand)
                if bad.any():
                    cand[bad] = prev_c[active][bad]
                new_c[active] = cand
            self.covars_ = np.maximum(new_c, self.min_covar)
        elif "c" in self.params:
            super()._do_mstep(stats)


def _init_bakis_params(
    sequences: Sequence[np.ndarray],
    n_states: int,
    n_mix: int,
    min_covar: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    all_frames = np.vstack(sequences)
    global_var = np.maximum(np.var(all_frames, axis=0), min_covar)
    dim = all_frames.shape[1]

    per_state: list[list[np.ndarray]] = [[] for _ in range(n_states)]
    for seq in sequences:
        for s_idx, chunk in enumerate(np.array_split(seq, n_states)):
            if len(chunk) > 0:
                per_state[s_idx].append(chunk)

    state_pts = [np.vstack(chunks) if chunks else all_frames for chunks in per_state]
    if n_mix == 1:
        means = np.stack([pts.mean(axis=0) for pts in state_pts])
        covars = np.stack(
            [
                np.maximum(np.var(pts, axis=0) if len(pts) > 1 else global_var, min_covar)
                for pts in state_pts
            ]
        )
        return means, covars, None

    means = np.zeros((n_states, n_mix, dim), dtype=np.float64)
    covars = np.zeros((n_states, n_mix, dim), dtype=np.float64)
    weights = np.full((n_states, n_mix), 1.0 / n_mix, dtype=np.float64)

    for s_idx, pts in enumerate(state_pts):
        state_var = np.maximum(np.var(pts, axis=0) if len(pts) > 1 else global_var, min_covar)
        unique_pts = np.unique(pts, axis=0)
        if len(unique_pts) >= n_mix:
            km = KMeans(n_clusters=n_mix, n_init=5, random_state=int(seed) + s_idx)
            assign = km.fit_predict(pts)
            means[s_idx] = km.cluster_centers_
            counts = np.bincount(assign, minlength=n_mix).astype(np.float64)
            weights[s_idx] = np.maximum(counts, 1.0)
            weights[s_idx] /= weights[s_idx].sum()
            for m_idx in range(n_mix):
                sub = pts[assign == m_idx]
                covars[s_idx, m_idx] = np.maximum(
                    np.var(sub, axis=0) if len(sub) > 1 else state_var,
                    min_covar,
                )
        else:
            rng = np.random.default_rng(int(seed) + s_idx)
            base_mean = pts.mean(axis=0)
            jitter = rng.normal(0.0, 0.05 * np.sqrt(state_var), size=(n_mix, dim))
            means[s_idx] = base_mean + jitter
            covars[s_idx] = state_var

    return means, covars, weights


def fit_bakis_hmm(
    sequences: Sequence[np.ndarray],
    n_states: int = 4,
    n_mix: int = 1,
    n_iter: int = 100,
    tol: float = 1e-4,
    min_covar: float = 1e-3,
    seed: int = 42,
) -> SafeGaussianHMM | SafeGMMHMM:
    """Fit a single-class Left-to-Right (Bakis) HMM using Baum-Welch EM."""
    lengths = np.array([len(x) for x in sequences], dtype=int)
    short_count = int((lengths < n_states).sum())
    if short_count > 0:
        raise SequenceGuardError(
            f"{short_count} training sequences have fewer frames than n_states={n_states}."
        )

    options = dict(
        n_components=n_states,
        covariance_type="diag",
        n_iter=n_iter,
        tol=tol,
        min_covar=min_covar,
        random_state=seed,
    )
    means, covars, weights = _init_bakis_params(sequences, n_states, n_mix, min_covar, seed)

    if n_mix == 1:
        model: SafeGaussianHMM | SafeGMMHMM = SafeGaussianHMM(
            init_params="",
            params="stmc",
            **options,
        )
    else:
        model = SafeGMMHMM(
            n_mix=n_mix,
            init_params="",
            params="stmcw",
            **options,
        )

    model.startprob_ = np.eye(1, n_states, dtype=np.float64)[0]
    model.transmat_ = 0.5 * (np.eye(n_states, dtype=np.float64) + np.eye(n_states, k=1, dtype=np.float64))
    model.transmat_[-1, -1] = 1.0
    model.means_ = means
    if n_mix == 1:
        model._covars_ = covars
    else:
        model.weights_ = weights
        model.covars_ = covars

    model.fit(np.vstack(sequences), lengths)

    history = list(model.monitor_.history)
    if (
        not history
        or not np.isfinite(history).all()
        or not np.isfinite(model.transmat_).all()
        or not np.allclose(model.transmat_.sum(axis=1), 1.0)
    ):
        raise ArithmeticError("Non-finite EM log-likelihood or invalid transition matrix.")

    variances = model._covars_ if n_mix == 1 else model.covars_
    if not np.isfinite(variances).all() or float(np.min(variances)) <= 0.0:
        raise ArithmeticError("Non-positive or non-finite diagonal covariance entries.")

    return model


def score_utterance(
    models_by_label: dict[str, SafeGaussianHMM | SafeGMMHMM],
    labels: Sequence[str],
    features: np.ndarray,
) -> np.ndarray:
    """Compute log-likelihood P(O | lambda_c) across all 52 word HMMs."""
    scores = np.array([float(models_by_label[lbl].score(features)) for lbl in labels], dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ArithmeticError("Non-finite HMM recognition score encountered.")
    return scores


def decode_viterbi_winner(
    models_by_label: dict[str, SafeGaussianHMM | SafeGMMHMM],
    labels: Sequence[str],
    features: np.ndarray,
) -> dict[str, Any]:
    """Predict winning word class and decode its Viterbi optimal state sequence."""
    scores = score_utterance(models_by_label, labels, features)
    order = np.argsort(-scores, kind="stable")
    pred_idx = int(order[0])
    second_idx = int(order[1]) if len(order) > 1 else pred_idx
    pred_label = str(labels[pred_idx])
    model = models_by_label[pred_label]
    logprob, state_seq = model.decode(features, algorithm="viterbi")
    return {
        "prediction": pred_label,
        "second": str(labels[second_idx]),
        "score": float(scores[pred_idx]),
        "logprob": float(logprob),
        "states": [int(s) for s in state_seq],
        "n_states": int(model.n_components),
    }
