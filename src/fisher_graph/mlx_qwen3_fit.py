"""Calibration and differentiable fitting for the MLX Qwen graph runtime.

Captures, sufficient statistics, and optimization use MLX arrays. Factorizations
use MLX's float32 CPU linear algebra by default; ``numpy_float64`` is an explicit
host precision reference, never an implicit fallback. Importing this module does
not import MLX. These are development fitting tools, not qualification gates.
Set MLX_ENABLE_TF32=0 before importing MLX for full-precision float32 Metal
matrix products. Reports record the environment setting; it is not changed
after the backend has initialized.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import math
import os
from typing import Any, Mapping, Sequence

import numpy as np


def _mx():
    return importlib.import_module("mlx.core")


def _positive(value: float, name: str, *, zero: bool = False) -> float:
    if isinstance(value, bool) or not math.isfinite(float(value)) or (
        float(value) < 0 if zero else float(value) <= 0
    ):
        raise ValueError(f"{name} must be finite and {'nonnegative' if zero else 'positive'}")
    return float(value)


def _rank(value: int, maximum: int, name: str) -> int:
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [1, {maximum}]")
    return value


def _rows(value: Any, name: str):
    mx = _mx()
    rows = mx.array(value, dtype=mx.float32)
    if rows.ndim != 2 or min(rows.shape) == 0:
        raise ValueError(f"{name} must be a nonempty row matrix")
    if not bool(mx.all(mx.isfinite(rows)).item()):
        raise ValueError(f"{name} must contain finite values")
    return rows


def _weights(weights: Any, count: int):
    mx = _mx()
    w = mx.ones((count,), dtype=mx.float32) if weights is None else mx.array(weights, dtype=mx.float32)
    if w.shape != (count,) or not bool(mx.all(mx.isfinite(w) & (w >= 0)).item()):
        raise ValueError("row weights must be finite, nonnegative, and match rows")
    mass = float(mx.sum(w).item())
    if mass <= 0:
        raise ValueError("row weights need positive total mass")
    return w / mass


def _batch(batch: Mapping[str, Any]) -> dict[str, Any]:
    mx = _mx()
    ids = mx.array(batch["input_ids"], dtype=mx.int32)
    if ids.ndim != 2 or min(ids.shape) == 0:
        raise ValueError("input_ids must be a nonempty batch of sequences")
    mask = mx.array(batch.get("attention_mask", mx.ones_like(ids)), dtype=mx.bool_)
    if mask.shape != ids.shape or not bool(mx.any(mask).item()):
        raise ValueError("attention_mask must match input_ids and contain valid tokens")
    result = {"input_ids": ids, "attention_mask": mask}
    if "position_ids" in batch:
        result["position_ids"] = mx.array(batch["position_ids"], dtype=mx.int32)
    return result


def _select_valid(values: Any, mask: Any):
    mx = _mx()
    if values.shape[:2] != mask.shape:
        raise ValueError("capture and attention mask shapes disagree")
    indices = mx.array(np.flatnonzero(np.asarray(mask).reshape(-1)), dtype=mx.int32)
    return mx.take(values.reshape((-1, values.shape[-1])), indices, axis=0)


def _next_token_targets(runtime, raw, batch):
    valid = np.asarray(batch["attention_mask"])
    ids = np.asarray(batch["input_ids"])
    labels = np.asarray(raw.get("labels", ids))
    if labels.shape != ids.shape or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("labels must be integer and match input_ids")
    lexical = next(runtime.parameters[name] for name in ("lexical.head_weight", "lexical.weight", "lexical.codebook") if name in runtime.parameters)
    for b, t in np.argwhere(valid[:, :-1] & valid[:, 1:]):
        target = int(labels[b, t + 1])
        if target == -100:
            continue
        if not 0 <= target < lexical.shape[0]:
            raise ValueError("supervised label is outside the runtime vocabulary")
        yield int(b), int(t), target


@dataclass(frozen=True)
class MLXMoments:
    mean: Any
    covariance: Any
    second_moment: Any
    row_count: int


def weighted_moments(rows: Any, row_weights: Any = None) -> MLXMoments:
    """Population moments; weights are normalized to sum to one."""
    mx = _mx()
    x = _rows(rows, "rows")
    w = _weights(row_weights, x.shape[0])
    mean = mx.sum(x * w[:, None], axis=0)
    centered = x - mean
    covariance = centered.T @ (centered * w[:, None])
    second = x.T @ (x * w[:, None])
    mx.eval(mean, covariance, second)
    return MLXMoments(mean, covariance, second, x.shape[0])


def capture_runtime_rows(runtime: Any, batches: Sequence[Mapping[str, Any]], sites: Sequence[str]) -> dict[str, Any]:
    """Capture real runtime boundaries, excluding padding before concatenation.

    The caller chooses the calibration batches. No evaluation examples are
    selected or loaded by this function. Captured arrays are stop-gradient data.
    """
    mx = _mx()
    names = tuple(sites)
    if not names or len(set(names)) != len(names) or not batches:
        raise ValueError("capture requires batches and unique site names")
    collected: dict[str, list[Any]] = {name: [] for name in names}
    for raw in batches:
        batch = _batch(raw)
        output = runtime(**batch, capture=names, return_logits=False)
        for name in names:
            if name not in output.captures:
                raise ValueError(f"runtime did not capture {name}")
            values = _select_valid(output.captures[name], batch["attention_mask"])
            collected[name].append(mx.stop_gradient(values))
        mx.eval([v[-1] for v in collected.values()])
    result = {name: mx.concatenate(values, axis=0) for name, values in collected.items()}
    mx.eval(result)
    return result


def capture_empirical_token_fisher(
    runtime: Any,
    batches: Sequence[Mapping[str, Any]],
    sites: Sequence[str],
    *,
    max_tokens: int = 64,
    full_matrix: bool = False,
) -> dict[str, Any]:
    """Exact observed-next-token score VJPs, bounded by ``max_tokens``.

    Each supervised next-token NLL is differentiated separately, avoiding the
    cross-token terms produced by squaring a summed-loss gradient. When total
    supervised positions exceed ``max_tokens``, targets are deterministically
    stratified across all batches and sequence positions rather than taking
    only a prefix of the first sequence. For each site we pool squared
    gradients over valid boundary positions, then average over objectives.
    Cross-position Fisher blocks are intentionally omitted.
    """
    mx = _mx()
    _rank(max_tokens, 2**31 - 1, "max_tokens")
    names = tuple(sites)
    if not names or len(set(names)) != len(names):
        raise ValueError("Fisher capture requires unique site names")
    prepared = []
    all_targets: list[tuple[int, int, int, int]] = []
    for b_idx, raw in enumerate(batches):
        batch = _batch(raw)
        prepared.append(batch)
        for b, t, target in _next_token_targets(runtime, raw, batch):
            all_targets.append((b_idx, b, t, target))
    if not all_targets:
        raise ValueError("Fisher capture requires at least one supervised next token")
    if len(all_targets) > max_tokens:
        sel_idx = np.linspace(0, len(all_targets) - 1, max_tokens, dtype=int)
        selected_targets = [all_targets[int(i)] for i in sel_idx]
    else:
        selected_targets = all_targets
    by_batch: dict[int, list[tuple[int, int, int]]] = {}
    for b_idx, b, t, target in selected_targets:
        by_batch.setdefault(b_idx, []).append((b, t, target))
    diagonal: dict[str, Any] = {}
    matrices: dict[str, Any] = {}
    count = 0
    for b_idx, batch_targets in by_batch.items():
        batch = prepared[b_idx]
        captured = runtime(**batch, capture=names, return_logits=False).captures
        if any(name not in captured for name in names):
            raise ValueError("requested Fisher site was not captured")
        perturbations = {name: mx.zeros_like(captured[name]) for name in names}
        for name in names:
            diagonal.setdefault(name, mx.zeros((captured[name].shape[-1],), dtype=mx.float32))
            if full_matrix:
                width = captured[name].shape[-1]
                matrices.setdefault(name, mx.zeros((width, width), dtype=mx.float32))
        for b, t, target in batch_targets:

            def token_nll(delta):
                logits = runtime(**batch, perturbations=delta).logits[b, t].astype(mx.float32)
                return mx.logsumexp(logits) - logits[target]

            grads = mx.grad(token_nll)(perturbations)
            for name, gradient in grads.items():
                rows = _select_valid(gradient, batch["attention_mask"]).astype(mx.float32)
                diagonal[name] = diagonal[name] + mx.sum(rows * rows, axis=0)
                if full_matrix:
                    matrices[name] = matrices[name] + rows.T @ rows
            count += 1
            mx.eval(diagonal, matrices)
            mx.clear_cache()
    result = {
        "diagonal": {name: value / count for name, value in diagonal.items()},
        "matrices": {name: value / count for name, value in matrices.items()},
        "objective_count": count,
        "max_tokens": max_tokens,
        "kind": "observed_next_token_score_fisher_pooled_boundary_positions",
        "cross_position_blocks_included": False,
        "mlx_enable_tf32": os.environ.get("MLX_ENABLE_TF32", "backend_default"),
    }
    mx.eval(result["diagonal"], result["matrices"])
    return result


def capture_hutchinson_model_fisher(
    runtime: Any,
    batches: Sequence[Mapping[str, Any]],
    sites: Sequence[str],
    *,
    num_probes: int = 8,
    seed: int = 0,
) -> dict[str, Any]:
    """Unbiased full-batch next-token model Fisher via Rademacher + Gumbel-categorical probes.

    For each probe k = 1..K, draws y_{b,t} ~ p_theta(. | x_{b,<=t}) and independent
    Rademacher signs eps_{b,t} in {-1, +1} across all valid positions simultaneously,
    differentiating sum_{b,t} eps_{b,t} log p_theta(y_{b,t} | x_{b,<=t}). Because
    E[eps_{b,t} eps_{b',t'}] = delta_{bb'} delta_{tt'}, cross-position products vanish
    in expectation while covering every token in ``batches`` in K backward passes.
    """
    mx = _mx()
    _rank(num_probes, 10_000, "num_probes")
    names = tuple(sites)
    if not names or len(set(names)) != len(names) or not batches:
        raise ValueError("Fisher capture requires batches and unique site names")
    diagonal: dict[str, Any] = {}
    total_valid = 0
    probe_counter = 0
    for raw in batches:
        batch = _batch(raw)
        mask = batch["attention_mask"]
        n_valid = int(mx.sum(mask).item())
        if n_valid == 0:
            continue
        base_out = runtime(**batch, capture=names, return_logits=True)
        captured = base_out.captures
        if any(name not in captured for name in names):
            raise ValueError("requested Fisher site was not captured")
        base_logits = mx.stop_gradient(base_out.logits.astype(mx.float32))
        mx.eval(base_logits)
        perturbations = {name: mx.zeros_like(captured[name]) for name in names}
        for name in names:
            diagonal.setdefault(name, mx.zeros((captured[name].shape[-1],), dtype=mx.float32))
        mask_f = mask.astype(mx.float32)
        for _ in range(num_probes):
            key_u = mx.random.key(int(seed) * 100_003 + probe_counter * 2 + 1)
            key_s = mx.random.key(int(seed) * 100_003 + probe_counter * 2 + 2)
            probe_counter += 1
            u = mx.random.uniform(1e-6, 1.0 - 1e-6, shape=base_logits.shape, key=key_u)
            sampled_y = mx.stop_gradient(mx.argmax(base_logits - mx.log(-mx.log(u)), axis=-1))
            signs = mx.stop_gradient(
                mx.where(mx.random.bernoulli(0.5, shape=mask.shape, key=key_s), 1.0, -1.0) * mask_f
            )
            mx.eval(sampled_y, signs)

            def probe_logp(delta):
                logits = runtime(**batch, perturbations=delta).logits.astype(mx.float32)
                log_z = mx.logsumexp(logits, axis=-1)
                chosen = mx.take_along_axis(logits, sampled_y[..., None], axis=-1)[..., 0]
                return mx.sum(signs * (chosen - log_z))

            grads = mx.grad(probe_logp)(perturbations)
            for name, gradient in grads.items():
                rows = _select_valid(gradient, mask).astype(mx.float32)
                diagonal[name] = diagonal[name] + mx.sum(rows * rows, axis=0) / float(num_probes)
            mx.eval(diagonal)
            mx.clear_cache()
        total_valid += n_valid
    if total_valid == 0:
        raise ValueError("Fisher capture requires at least one valid token")
    result = {
        "diagonal": {name: value / float(total_valid) for name, value in diagonal.items()},
        "matrices": {},
        "objective_count": total_valid,
        "num_probes": num_probes,
        "kind": "hutchinson_rademacher_model_fisher_pooled_boundary_positions",
        "cross_position_blocks_included": False,
        "mlx_enable_tf32": os.environ.get("MLX_ENABLE_TF32", "backend_default"),
    }
    mx.eval(result["diagonal"])
    return result


def capture_parameter_fisher(
    runtime: Any,
    batches: Sequence[Mapping[str, Any]],
    parameter_names: Sequence[str],
    *,
    max_tokens: int = 64,
) -> dict[str, Any]:
    """Observed-token diagonal parameter Fisher for an explicit small leaf set.

    The returned ``diagonal`` can be passed directly to ``optimize_trajectory``.
    Gradients are computed separately per token and averaged after squaring;
    unselected parameters are fixed and never receive gradient buffers.
    """
    mx = _mx()
    _rank(max_tokens, 2**31 - 1, "max_tokens")
    names = tuple(parameter_names)
    if not names or len(set(names)) != len(names) or any(name not in runtime.parameters for name in names):
        raise ValueError("parameter_names must name unique existing runtime parameters")
    selected = {name: runtime.parameters[name].astype(mx.float32) for name in names}
    deployment_dtypes = {name: runtime.parameters[name].dtype for name in names}
    diagonal = {name: mx.zeros_like(value) for name, value in selected.items()}
    count = 0
    for raw in batches:
        batch = _batch(raw)
        for b, t, target in _next_token_targets(runtime, raw, batch):
            def token_nll(parameters):
                deployed = {name: value.astype(deployment_dtypes[name]) for name, value in parameters.items()}
                logits = runtime(**batch, parameters={**runtime.parameters, **deployed}).logits[b, t].astype(mx.float32)
                return mx.logsumexp(logits) - logits[target]

            gradients = mx.grad(token_nll)(selected)
            diagonal = {name: diagonal[name] + gradient * gradient for name, gradient in gradients.items()}
            mx.eval(diagonal)
            count += 1
            if count >= max_tokens:
                break
        if count >= max_tokens:
            break
    if not count:
        raise ValueError("parameter Fisher requires at least one supervised next token")
    diagonal = {name: value / count for name, value in diagonal.items()}
    mx.eval(diagonal)
    return {
        "diagonal": diagonal, "objective_count": count, "max_tokens": max_tokens,
        "kind": "observed_next_token_diagonal_parameter_fisher",
        "selected_parameters": list(names),
        "deployment_dtypes": {name: str(dtype) for name, dtype in deployment_dtypes.items()},
        "mlx_enable_tf32": os.environ.get("MLX_ENABLE_TF32", "backend_default"),
    }


class _Solver:
    def __init__(self, backend: str):
        if backend not in {"mlx", "numpy_float64"}:
            raise ValueError("solver must be mlx or numpy_float64")
        self.backend = backend

    def solve(self, gram, rhs):
        mx = _mx()
        if self.backend == "numpy_float64":
            result = np.linalg.solve(np.asarray(gram).astype(np.float64), np.asarray(rhs).astype(np.float64))
            return mx.array(result.astype(np.float32))
        return mx.linalg.solve(gram, rhs, stream=mx.cpu)

    def eigh(self, matrix):
        mx = _mx()
        symmetric = (matrix + matrix.T) * 0.5
        if self.backend == "numpy_float64":
            values, vectors = np.linalg.eigh(np.asarray(symmetric).astype(np.float64))
            return mx.array(values.astype(np.float32)), mx.array(vectors.astype(np.float32))
        return mx.linalg.eigh(symmetric, stream=mx.cpu)

    def svd(self, matrix):
        mx = _mx()
        if self.backend == "numpy_float64":
            u, s, vh = np.linalg.svd(np.asarray(matrix).astype(np.float64), full_matrices=False)
            return tuple(mx.array(x.astype(np.float32)) for x in (u, s, vh))
        return mx.linalg.svd(matrix, stream=mx.cpu)


def _leading_basis(gram, rank: int, solver: _Solver):
    mx = _mx()
    _, eigenvectors = solver.eigh(gram)
    basis = eigenvectors[:, -rank:][:, ::-1]
    pivot = mx.argmax(mx.abs(basis), axis=0)
    signs = mx.where(mx.take_along_axis(basis, pivot[None, :], axis=0) < 0, -1.0, 1.0)
    return basis * signs


def anchored_ridge(
    features: Any,
    targets: Any,
    *,
    row_weights: Any = None,
    anchor: Any = None,
    relative_ridge: float = 0.01,
    solver: str = "mlx",
):
    """Trace-relative weighted ridge, returning a [features, outputs] matrix.

    ``numpy_float64`` accumulates and solves this regression on the host in
    float64, then explicitly casts its result to the runtime's float32.
    """
    mx = _mx()
    backend = _Solver(solver)
    ridge = _positive(relative_ridge, "relative_ridge")
    x, y = _rows(features, "features"), _rows(targets, "targets")
    if x.shape[0] != y.shape[0]:
        raise ValueError("feature and target row counts differ")
    w = _weights(row_weights, x.shape[0])
    initial = mx.zeros((x.shape[1], y.shape[1])) if anchor is None else _rows(anchor, "anchor")
    if initial.shape != (x.shape[1], y.shape[1]):
        raise ValueError("anchor shape does not match regression")
    if solver == "numpy_float64":
        xn, yn, wn, an = [np.asarray(v).astype(np.float64) for v in (x, y, w, initial)]
        gram = xn.T @ (xn * wn[:, None])
        penalty = ridge * max(float(np.trace(gram)) / x.shape[1], 1e-12)
        fitted = np.linalg.solve(gram + penalty * np.eye(x.shape[1]), xn.T @ (yn * wn[:, None]) + penalty * an)
        result = mx.array(fitted.astype(np.float32))
    else:
        gram = x.T @ (x * w[:, None])
        penalty = ridge * mx.maximum(mx.sum(mx.diag(gram)) / x.shape[1], 1e-12)
        result = backend.solve(gram + penalty * mx.eye(x.shape[1]), x.T @ (y * w[:, None]) + penalty * initial)
    mx.eval(result)
    if not bool(mx.all(mx.isfinite(result)).item()):
        raise FloatingPointError("ridge solve produced nonfinite coefficients")
    return result


@dataclass(frozen=True)
class MLXFitResult:
    runtime: Any
    updates: Mapping[str, Any]
    report: Mapping[str, Any]


def _require_no_incident_transports(runtime: Any, site: str) -> None:
    if any(edge["source"] == site or edge["target"] == site for edge in runtime.config.get("transports", ())):
        raise ValueError("refitting this site would change an existing transport vocabulary; refit transports jointly first")


def _output_fisher_sqrt(fisher_diagonal: Mapping[str, Any] | None, key: str, out_dim: int):
    if fisher_diagonal is None or key not in fisher_diagonal:
        return None, None
    mx = _mx()
    f_vec = mx.maximum(mx.array(fisher_diagonal[key], dtype=mx.float32), 1e-12)
    if f_vec.shape != (out_dim,):
        raise ValueError(f"Fisher diagonal for {key} must have shape ({out_dim},)")
    f_norm = f_vec / mx.maximum(mx.mean(f_vec), 1e-12)
    f_sqrt = mx.sqrt(f_norm)
    return f_sqrt, 1.0 / mx.maximum(f_sqrt, 1e-6)


def _compensated_target(
    y_default: Any,
    *,
    input_site: str,
    target_site: str | Sequence[str],
    captures: Mapping[str, Any],
    teacher_captures: Mapping[str, Any] | None,
    drift_gain: float,
):
    if teacher_captures is None:
        return y_default
    gain = float(drift_gain)
    if not math.isfinite(gain):
        raise ValueError("drift_gain must be finite")
    sites = (target_site,) if isinstance(target_site, str) else tuple(target_site)
    if all(s in teacher_captures for s in sites):
        y_teacher = _rows(teacher_captures[sites[0]], f"teacher {sites[0]}")
        for extra in sites[1:]:
            y_teacher = y_teacher + _rows(teacher_captures[extra], f"teacher {extra}")
    else:
        y_teacher = y_default
    if gain != 0.0 and input_site in captures and input_site in teacher_captures:
        t_in = _rows(teacher_captures[input_site], f"teacher {input_site}")
        s_in = _rows(captures[input_site], f"student {input_site}")
        if t_in.shape != s_in.shape or t_in.shape != y_teacher.shape:
            raise ValueError("teacher/student residual-stream captures must align in shape")
        return y_teacher + gain * (t_in - s_in)
    return y_teacher


def _conditional_swiglu_importance(act_weighted_np: np.ndarray, col_fisher_np: np.ndarray, ridge: float) -> np.ndarray:
    """Exact priority-ordered Cholesky / Woodbury OBS conditional neuron importance.

    Orders neurons by marginal Pullback-Fisher energy, then evaluates each neuron's
    residual activation variance orthogonal to all higher-priority neurons via
    O(min(N, M)^2 max(N, M)) block-Woodbury Cholesky so leaders of collinear groups
    keep full importance while redundant copies are demoted.
    """
    n_rows, m_units = act_weighted_np.shape
    act_sq = np.sum(act_weighted_np ** 2, axis=0)
    marginal = act_sq * col_fisher_np
    if m_units <= 1:
        return marginal
    order = np.argsort(-marginal)
    a_ord = act_weighted_np[:, order]
    lam0 = max(float(ridge), 1e-3) * max(float(np.sum(act_sq)) / max(m_units, 1), 1e-12)
    if n_rows >= m_units:
        h_mat = a_ord.T @ a_ord + lam0 * np.eye(m_units, dtype=np.float64)
        cond_var_ord = np.maximum(np.diag(np.linalg.cholesky(h_mat)) ** 2 - lam0, 0.0)
    else:
        proj = np.eye(n_rows, dtype=np.float64)
        cond_var_ord = np.empty(m_units, dtype=np.float64)
        bs = 128
        for start in range(0, m_units, bs):
            ab = a_ord[:, start : start + bs]
            zb = proj @ ab
            mb = ab.T @ zb + lam0 * np.eye(ab.shape[1], dtype=np.float64)
            lb = np.linalg.cholesky(mb)
            cond_var_ord[start : start + bs] = np.maximum(np.diag(lb) ** 2 - lam0, 0.0)
            vb = np.linalg.solve(lb, zb.T)
            proj = proj - vb.T @ vb
    cond_imp = np.empty(m_units, dtype=np.float64)
    cond_imp[order] = cond_var_ord * col_fisher_np[order]
    return cond_imp


def _quantize_down_weight_gptq(
    w_refit: np.ndarray,
    a_kept: np.ndarray,
    *,
    q_gs: int,
    q_bits: int,
    q_mode: str,
    deployment_dtype: Any,
):
    """Exact Cholesky block-GPTQ error-feedback 4-bit quantizer for down_weight."""
    mx = _mx()
    k = int(w_refit.shape[1])
    n_groups = k // q_gs
    if n_groups <= 1 or k % q_gs != 0:
        wq, sq, bq = mx.quantize(mx.array(w_refit, dtype=deployment_dtype),
                                 group_size=q_gs, bits=q_bits, mode=q_mode)
        w_dep = mx.dequantize(wq, scales=sq, biases=bq,
                              group_size=q_gs, bits=q_bits, mode=q_mode).astype(mx.float32)
        return wq, sq, bq, w_dep
    w_cur = w_refit.astype(np.float64).copy()
    n_rows = int(a_kept.shape[0])
    lam_q = 0.02 * max(float(np.sum(a_kept * a_kept)) / max(k, 1), 1e-12)
    if n_rows < k:
        # Woodbury inverse of (A^T A + lam_q I_k): one N x N solve instead of k x k inverse.
        g_dual = a_kept @ a_kept.T + lam_q * np.eye(n_rows, dtype=np.float64)
        v_mat = np.linalg.solve(g_dual, a_kept)
        h_inv = -(a_kept.T @ v_mat) / lam_q
        h_inv[np.diag_indices_from(h_inv)] += 1.0 / lam_q
    else:
        h_mat = a_kept.T @ a_kept + lam_q * np.eye(k, dtype=np.float64)
        h_inv = np.linalg.inv(h_mat)
    l_inv = np.linalg.cholesky(h_inv)
    del h_inv
    wq_list, sq_list, bq_list = [], [], []
    for g in range(n_groups):
        s, e = g * q_gs, (g + 1) * q_gs
        w_blk = mx.array(w_cur[:, s:e].astype(np.float32), dtype=deployment_dtype)
        wq_g, sq_g, bq_g = mx.quantize(w_blk, group_size=q_gs, bits=q_bits, mode=q_mode)
        w_deq = np.asarray(
            mx.dequantize(wq_g, scales=sq_g, biases=bq_g, group_size=q_gs, bits=q_bits, mode=q_mode).astype(mx.float32),
            dtype=np.float64,
        )
        wq_list.append(wq_g)
        sq_list.append(sq_g)
        bq_list.append(bq_g)
        if e < k:
            err_g = w_cur[:, s:e] - w_deq
            step = np.linalg.solve(l_inv[s:e, s:e], err_g.T).T
            w_cur[:, e:] = w_cur[:, e:] - step @ l_inv[e:, s:e].T
    wq = mx.concatenate(wq_list, axis=1)
    sq = mx.concatenate(sq_list, axis=1)
    bq = mx.concatenate(bq_list, axis=1)
    w_dep = mx.dequantize(wq, scales=sq, biases=bq, group_size=q_gs, bits=q_bits, mode=q_mode).astype(mx.float32)
    return wq, sq, bq, w_dep


def fit_reduced_attention(
    runtime: Any,
    layer_index: int,
    captures: Mapping[str, Any],
    *,
    input_rank: int,
    output_rank: int,
    fisher_diagonal: Mapping[str, Any] | None = None,
    row_weights: Any = None,
    relative_ridge: float = 0.01,
    solver: str = "mlx",
) -> MLXFitResult:
    """Fit usable Q/K/V and O factors from normalized inputs and contexts.

    The input metric uses Q/K norm gains and grouped-query V/O sensitivity;
    it is an activation-weighted operator pullback proxy, not measured Fisher.
    Output approximation minimizes captured context-weighted operator error.
    Qwen has no post-attention RMSNorm, so no Gemma delta normalization is used.
    Fitted coefficients are exported in the source attention's deployment dtype.
    """
    mx = _mx()
    backend = _Solver(solver)
    ridge = _positive(relative_ridge, "relative_ridge")
    prefix = f"attention.{layer_index}."
    _require_no_incident_transports(runtime, prefix[:-1])
    p = runtime.parameters
    quantized = prefix + "q_weight.scales" in p
    if quantized:
        quant = runtime.config.get("quantization") or {}
        q_gs, q_bits, q_mode = (int(quant.get("group_size", 64)), int(quant.get("bits", 4)),
                                str(quant.get("mode", "affine")))
        deployment_dtype = p[prefix + "q_weight.scales"].dtype

        def dense(key):
            return mx.dequantize(p[key], scales=p[key + ".scales"], biases=p.get(key + ".biases"),
                                 group_size=q_gs, bits=q_bits, mode=q_mode).astype(mx.float32)
    else:
        deployment_dtype = p[prefix + "q_weight"].dtype

        def dense(key):
            return p[key].astype(mx.float32)

    if prefix + "input_basis" in p:
        raise ValueError("attention fitting requires an exact source attention")
    x = _rows(captures[prefix + "normalized"], "normalized inputs")
    contexts = _rows(captures[prefix + "context"], "attention contexts")
    if len(x) != len(contexts):
        raise ValueError("input/context capture rows must align")
    q, k, v, out = [dense(prefix + key) for key in ("q_weight", "k_weight", "v_weight", "output_decoder_weight")]
    _rank(input_rank, x.shape[1], "input_rank")
    _rank(output_rank, min(out.shape), "output_rank")
    weights = _weights(row_weights, x.shape[0])
    config = runtime.layers[layer_index]["attention"]
    head_dim = int(config["head_dimension"])

    def qk_effective(weight, key):
        gain = p.get(prefix + key)
        if gain is None:
            return weight
        spec = config.get("qk_norm", {})
        gain = gain + 1 if spec.get("scale_parameterization") == "unit_offset" else gain
        scale = mx.maximum(mx.abs(gain), 1e-3)
        if key == "q_norm_weight" and config.get("output_gate", False):
            scale = mx.concatenate((scale, mx.ones_like(scale)), axis=0)
        return weight * mx.tile(scale, weight.shape[0] // scale.shape[0])[:, None]

    f_sqrt, f_inv_sqrt = _output_fisher_sqrt(fisher_diagonal, prefix + "output", int(out.shape[0]))
    out_metric = out * f_sqrt[:, None] if f_sqrt is not None else out
    qe, ke = qk_effective(q, "q_norm_weight"), qk_effective(k, "k_norm_weight")
    repeats = int(config["query_heads"]) // int(config["key_value_heads"])
    # GQA repeats each KV head consecutively, not the entire KV matrix.
    repeated_v = mx.repeat(v.reshape((-1, head_dim, v.shape[1])), repeats, axis=0).reshape((out.shape[1], v.shape[1]))
    ve = out_metric @ repeated_v
    grams = [w.T @ w for w in (qe, ke, ve)]
    metric = sum(scale * g / mx.maximum(mx.sum(mx.diag(g)), 1e-12) for scale, g in zip((1.0, 1.0, 2.0), grams))
    cov = x.T @ (x * weights[:, None])
    cov = cov + ridge * mx.maximum(mx.sum(mx.diag(cov)) / x.shape[1], 1e-12) * mx.eye(x.shape[1])
    basis = _leading_basis(cov @ metric @ cov, input_rank, backend)
    if quantized and input_rank == x.shape[1]:
        reconstruction = basis.T
    else:
        reconstruction = anchored_ridge(x @ basis, x, row_weights=weights, anchor=basis.T, relative_ridge=ridge, solver=solver)

    cc = contexts.T @ (contexts * weights[:, None])
    cc = cc + ridge * mx.maximum(mx.sum(mx.diag(cc)) / cc.shape[0], 1e-12) * mx.eye(cc.shape[0])
    if quantized:
        out_gram = out_metric @ cc @ out_metric.T
        v_out = _leading_basis(out_gram, output_rank, backend)
        encoder_raw = v_out.T @ out_metric
        mode_scale = mx.sqrt(mx.maximum(mx.sqrt(mx.sum(encoder_raw * encoder_raw, axis=1)), 1e-6))
        encoder = encoder_raw / mode_scale[:, None]
        decoder = v_out * mode_scale[None, :]
    else:
        values, vectors = backend.eigh(cc)
        floor = mx.maximum(mx.max(values) * 1e-7, 1e-12)
        roots = mx.sqrt(mx.maximum(values, floor))
        square_root = (vectors * roots) @ vectors.T
        inverse_root = (vectors / roots) @ vectors.T
        u, singular, vh = backend.svd(square_root @ out_metric.T)
        root_s = mx.sqrt(mx.maximum(singular[:output_rank], 0))
        encoder = (inverse_root @ (u[:, :output_rank] * root_s)).T
        decoder = (root_s[:, None] * vh[:output_rank, :]).T
    if f_inv_sqrt is not None:
        decoder = decoder * f_inv_sqrt[:, None]

    if quantized and input_rank == x.shape[1]:
        updates = {}
        dense_updates = {
            prefix + "output_encoder_weight": encoder,
            prefix + "output_decoder_weight": decoder,
        }
    else:
        updates = {prefix + "input_basis": basis.astype(deployment_dtype)}
        dense_updates = {
            prefix + "q_weight": q @ reconstruction.T,
            prefix + "k_weight": k @ reconstruction.T,
            prefix + "v_weight": v @ reconstruction.T,
            prefix + "output_encoder_weight": encoder,
            prefix + "output_decoder_weight": decoder,
        }
    for name, value in dense_updates.items():
        if quantized:
            if value.shape[-1] % q_gs:
                raise ValueError(f"reduced {name} input dimension must be a multiple of the quantization group_size")
            w_q, scales, biases = mx.quantize(value.astype(deployment_dtype),
                                              group_size=q_gs, bits=q_bits, mode=q_mode)
            updates[name], updates[name + ".scales"], updates[name + ".biases"] = w_q, scales, biases
        else:
            updates[name] = value.astype(deployment_dtype)
    mx.eval(updates)

    def deployed(key):
        if quantized:
            return mx.dequantize(updates[key], scales=updates[key + ".scales"],
                                 biases=updates[key + ".biases"],
                                 group_size=q_gs, bits=q_bits, mode=q_mode).astype(mx.float32)
        return updates[key].astype(mx.float32)

    approximation = ((contexts @ deployed(prefix + "output_encoder_weight").T)
                     @ deployed(prefix + "output_decoder_weight").T).astype(mx.float32)
    reference = (contexts @ out.T).astype(mx.float32)
    error = mx.sqrt(mx.sum((approximation - reference) ** 2) / mx.maximum(mx.sum(reference ** 2), 1e-12))
    return MLXFitResult(runtime.with_parameters(updates), updates, {
        "kind": "activation_weighted_attention_operator_pullback",
        "solver": solver, "capture_rows": x.shape[0],
        "input_rank": input_rank, "output_rank": output_rank,
        "context_output_relative_error": float(error.item()),
        "moment_dtype": "float32",
        "factorization_dtype": "float64" if solver == "numpy_float64" else "float32",
        "regression_accumulation_dtype": "float64" if solver == "numpy_float64" else "float32",
        "deployment_dtype": (f"quantized_{q_bits}bit_gs{q_gs}_{q_mode}" if quantized
                             else str(deployment_dtype)),
        "heldout_confirmation": False,
        "mlx_enable_tf32": os.environ.get("MLX_ENABLE_TF32", "backend_default"),
    })


def fit_reduced_deltanet(
    runtime: Any,
    layer_index: int,
    captures: Mapping[str, Any],
    *,
    input_rank: int,
    output_rank: int,
    fisher_diagonal: Mapping[str, Any] | None = None,
    row_weights: Any = None,
    relative_ridge: float = 0.01,
    solver: str = "mlx",
) -> MLXFitResult:
    """Fit input/output bottlenecks around a GatedDeltaNet block (Play 1).

    Reduces ``in_proj_qkv`` and ``in_proj_z`` through a shared activation-weighted
    operator pullback basis while leaving the tiny decay/write-rate projections
    (``in_proj_a``, ``in_proj_b``) unreduced so exponential state decay does not
    accumulate rank-truncation drift across long recurrences. Output projection
    ``out_proj`` is factored via gated-context-covariance whitened SVD.
    """
    mx = _mx()
    backend = _Solver(solver)
    ridge = _positive(relative_ridge, "relative_ridge")
    if not 0 <= layer_index < len(runtime.layers) or "deltanet" not in runtime.layers[layer_index]:
        raise ValueError("deltanet fitting requires a deltanet layer index")
    prefix = f"deltanet.{layer_index}."
    _require_no_incident_transports(runtime, prefix[:-1])
    p = runtime.parameters
    quantized = prefix + "qkv_weight.scales" in p
    if quantized:
        quant = runtime.config.get("quantization") or {}
        q_gs, q_bits, q_mode = (int(quant.get("group_size", 64)), int(quant.get("bits", 4)),
                                str(quant.get("mode", "affine")))
        deployment_dtype = p[prefix + "qkv_weight.scales"].dtype

        def dense(key):
            return mx.dequantize(p[key], scales=p[key + ".scales"], biases=p.get(key + ".biases"),
                                 group_size=q_gs, bits=q_bits, mode=q_mode).astype(mx.float32)
    else:
        deployment_dtype = p[prefix + "qkv_weight"].dtype

        def dense(key):
            return p[key].astype(mx.float32)

    if prefix + "input_basis" in p or prefix + "output_encoder_weight" in p:
        raise ValueError("deltanet fitting requires an exact source deltanet")
    x = _rows(captures[prefix + "normalized"], "normalized inputs")
    contexts = _rows(captures[prefix + "context"], "deltanet contexts")
    if len(x) != len(contexts):
        raise ValueError("input/context capture rows must align")
    qkv, z, out = [dense(prefix + key) for key in ("qkv_weight", "z_weight", "output_decoder_weight")]
    _rank(input_rank, x.shape[1], "input_rank")
    _rank(output_rank, min(out.shape), "output_rank")
    weights = _weights(row_weights, x.shape[0])
    dc = runtime.layers[layer_index]["deltanet"]
    k_total = int(dc["key_heads"]) * int(dc["key_head_dimension"])
    vh = int(dc["value_heads"])
    q_w, k_w, v_w = qkv[:k_total], qkv[k_total : 2 * k_total], qkv[2 * k_total :]
    norm_w = p.get(prefix + "norm_weight")
    if norm_w is not None:
        gain = norm_w.astype(mx.float32)
        if dc.get("norm", {}).get("scale_parameterization") == "unit_offset":
            gain = gain + 1.0
        gain_v = mx.tile(mx.maximum(mx.abs(gain), 1e-3), vh)[:, None]
        v_eff = v_w * gain_v
        z_eff = z * gain_v
    else:
        v_eff = v_w
        z_eff = z
    grams = [w.T @ w for w in (q_w, k_w, v_eff, z_eff)]
    metric = sum(scale * g / mx.maximum(mx.sum(mx.diag(g)), 1e-12) for scale, g in zip((1.0, 1.0, 2.0, 1.0), grams))
    cov = x.T @ (x * weights[:, None])
    cov = cov + ridge * mx.maximum(mx.sum(mx.diag(cov)) / x.shape[1], 1e-12) * mx.eye(x.shape[1])
    basis = _leading_basis(cov @ metric @ cov, input_rank, backend)
    if input_rank == x.shape[1]:
        reconstruction = basis.T
    else:
        reconstruction = anchored_ridge(
            x @ basis, x, row_weights=weights, anchor=basis.T, relative_ridge=ridge, solver=solver
        )

    f_sqrt, f_inv_sqrt = _output_fisher_sqrt(fisher_diagonal, prefix + "output", int(out.shape[0]))
    out_metric = out * f_sqrt[:, None] if f_sqrt is not None else out
    cc = contexts.T @ (contexts * weights[:, None])
    cc = cc + ridge * mx.maximum(mx.sum(mx.diag(cc)) / cc.shape[0], 1e-12) * mx.eye(cc.shape[0])
    out_gram = out_metric @ cc @ out_metric.T
    v_out = _leading_basis(out_gram, output_rank, backend)
    encoder_raw = v_out.T @ out_metric
    mode_scale = mx.sqrt(mx.maximum(mx.sqrt(mx.sum(encoder_raw * encoder_raw, axis=1)), 1e-6))
    encoder = encoder_raw / mode_scale[:, None]
    decoder = v_out * mode_scale[None, :]
    if f_inv_sqrt is not None:
        decoder = decoder * f_inv_sqrt[:, None]
    if quantized and input_rank == x.shape[1]:
        updates = {}
        dense_updates = {
            prefix + "output_encoder_weight": encoder,
            prefix + "output_decoder_weight": decoder,
        }
    else:
        updates = {prefix + "input_basis": basis.astype(deployment_dtype)}
        dense_updates = {
            prefix + "qkv_weight": qkv @ reconstruction.T,
            prefix + "z_weight": z @ reconstruction.T,
            prefix + "output_encoder_weight": encoder,
            prefix + "output_decoder_weight": decoder,
        }
    for name, value in dense_updates.items():
        if quantized:
            if value.shape[-1] % q_gs:
                raise ValueError(f"reduced {name} input dimension must be a multiple of the quantization group_size")
            w_q, scales, biases = mx.quantize(value.astype(deployment_dtype),
                                              group_size=q_gs, bits=q_bits, mode=q_mode)
            updates[name], updates[name + ".scales"], updates[name + ".biases"] = w_q, scales, biases
        else:
            updates[name] = value.astype(deployment_dtype)
    mx.eval(updates)

    def deployed(key):
        if quantized:
            return mx.dequantize(updates[key], scales=updates[key + ".scales"],
                                 biases=updates[key + ".biases"],
                                 group_size=q_gs, bits=q_bits, mode=q_mode).astype(mx.float32)
        return updates[key].astype(mx.float32)

    approximation = ((contexts @ deployed(prefix + "output_encoder_weight").T)
                     @ deployed(prefix + "output_decoder_weight").T).astype(mx.float32)
    reference = (contexts @ out.T).astype(mx.float32)
    error = mx.sqrt(mx.sum((approximation - reference) ** 2) / mx.maximum(mx.sum(reference ** 2), 1e-12))
    return MLXFitResult(runtime.with_parameters(updates), updates, {
        "kind": "activation_weighted_deltanet_operator_pullback",
        "solver": solver, "capture_rows": x.shape[0],
        "input_rank": input_rank, "output_rank": output_rank,
        "context_output_relative_error": float(error.item()),
        "moment_dtype": "float32",
        "factorization_dtype": "float64" if solver == "numpy_float64" else "float32",
        "regression_accumulation_dtype": "float64" if solver == "numpy_float64" else "float32",
        "deployment_dtype": (f"quantized_{q_bits}bit_gs{q_gs}_{q_mode}" if quantized
                             else str(deployment_dtype)),
        "heldout_confirmation": False,
        "mlx_enable_tf32": os.environ.get("MLX_ENABLE_TF32", "backend_default"),
    })


def fit_chart_deltanet(
    runtime: Any,
    layer_index: int,
    captures: Mapping[str, Any],
    *,
    value_rank: int,
    chart_count: int = 4,
    chart_rank: int = 16,
    generator_rank: int | None = None,
    fisher_diagonal: Mapping[str, Any] | None = None,
    row_weights: Any = None,
    relative_ridge: float = 0.01,
    temperature: float = 1.0,
    kmeans_iterations: int = 6,
    solver: str = "mlx",
) -> MLXFitResult:
    """Crush GatedDeltaNet ``out_proj`` via per-value-head bases + chart generators.

    1. Compresses each of the ``Hv`` value heads' ``Dv``-dimensional readout fiber
       through ``deltanet.{i}.value_basis`` (``[Hv, Dv, value_rank]``), crushing
       ``output_decoder_weight`` directly from ``[D, Hv * Dv]`` to
       ``[D, Hv * value_rank]`` with no full-width encoder matrix.
    2. Fits ``chart_count`` deflated residual-pullback charts + generator nodes
       (``chart_centers``, ``chart_bases``, ``chart_distance_scales``,
       ``local_generator_encoders``, ``chart_mode_decoders``) to the residual
       operator left behind by the crushed value fiber.
    """
    mx = _mx()
    backend = _Solver(solver)
    ridge = _positive(relative_ridge, "relative_ridge")
    temperature = _positive(temperature, "temperature")
    _rank(kmeans_iterations, 10_000, "kmeans_iterations")
    if not 0 <= layer_index < len(runtime.layers) or "deltanet" not in runtime.layers[layer_index]:
        raise ValueError("chart deltanet fitting requires a deltanet layer index")
    prefix = f"deltanet.{layer_index}."
    _require_no_incident_transports(runtime, prefix[:-1])
    p = runtime.parameters
    if prefix + "value_basis" in p or prefix + "chart_centers" in p or prefix + "output_encoder_weight" in p:
        raise ValueError("chart deltanet fitting requires an unreduced deltanet output")
    quantized = prefix + "output_decoder_weight.scales" in p
    if quantized:
        quant = runtime.config.get("quantization") or {}
        q_gs, q_bits, q_mode = (int(quant.get("group_size", 64)), int(quant.get("bits", 4)),
                                str(quant.get("mode", "affine")))
        deployment_dtype = p[prefix + "output_decoder_weight.scales"].dtype
        w_out = mx.dequantize(p[prefix + "output_decoder_weight"],
                              scales=p[prefix + "output_decoder_weight.scales"],
                              biases=p.get(prefix + "output_decoder_weight.biases"),
                              group_size=q_gs, bits=q_bits, mode=q_mode).astype(mx.float32)
    else:
        deployment_dtype = p[prefix + "output_decoder_weight"].dtype
        w_out = p[prefix + "output_decoder_weight"].astype(mx.float32)

    x = _rows(captures[prefix + "context"], "deltanet contexts")
    n, d_ctx = x.shape
    d_out = w_out.shape[0]
    dc = runtime.layers[layer_index]["deltanet"]
    vh, vd = int(dc["value_heads"]), int(dc["value_head_dimension"])
    _rank(value_rank, vd, "value_rank")
    _rank(chart_count, n, "chart_count")
    _rank(chart_rank, d_ctx, "chart_rank")
    generator_rank = chart_rank + 1 if generator_rank is None else generator_rank
    _rank(generator_rank, chart_rank + 1, "generator_rank")
    weights = _weights(row_weights, n)

    f_sqrt, _ = _output_fisher_sqrt(fisher_diagonal, prefix + "output", d_out)
    xh = x.reshape(n, vh, vd)
    wh_out = w_out.reshape(d_out, vh, vd)
    head_bases, w_crushed_list = [], []
    for h in range(vh):
        xh_h = xh[:, h, :]
        wh_h = wh_out[:, h, :]
        cov_h = xh_h.T @ (xh_h * weights[:, None])
        cov_h = cov_h + ridge * mx.maximum(mx.sum(mx.diag(cov_h)) / vd, 1e-12) * mx.eye(vd)
        wh_m = wh_h * f_sqrt[:, None] if f_sqrt is not None else wh_h
        m_h = wh_m.T @ wh_m
        u_h = _leading_basis(cov_h @ m_h @ cov_h, value_rank, backend)
        rec_h = (
            u_h.T
            if value_rank == vd
            else anchored_ridge(xh_h @ u_h, xh_h, row_weights=weights, anchor=u_h.T, relative_ridge=ridge, solver=solver)
        )
        head_bases.append(u_h)
        w_crushed_list.append(wh_h @ rec_h.T)
    value_basis = mx.stack(head_bases, axis=0)
    w_crushed = mx.concatenate(w_crushed_list, axis=1)

    updates = {prefix + "value_basis": value_basis.astype(deployment_dtype)}
    if quantized:
        if w_crushed.shape[-1] % q_gs:
            raise ValueError("crushed output_decoder_weight width must be a multiple of quantization group_size")
        wq, sc_q, bi_q = mx.quantize(w_crushed.astype(deployment_dtype), group_size=q_gs, bits=q_bits, mode=q_mode)
        updates[prefix + "output_decoder_weight"] = wq
        updates[prefix + "output_decoder_weight.scales"] = sc_q
        updates[prefix + "output_decoder_weight.biases"] = bi_q
        w_dep = mx.dequantize(wq, scales=sc_q, biases=bi_q, group_size=q_gs, bits=q_bits, mode=q_mode).astype(mx.float32)
    else:
        updates[prefix + "output_decoder_weight"] = w_crushed.astype(deployment_dtype)
        w_dep = updates[prefix + "output_decoder_weight"].astype(mx.float32)

    y_exact = x @ w_out.T
    z_base = mx.einsum("nhd,hdr->nhr", xh, value_basis.astype(mx.float32)).reshape(n, vh * value_rank)
    y_base = z_base @ w_dep.T
    residual = y_exact - y_base

    w_full_approx = mx.concatenate(
        [w_dep[:, h * value_rank : (h + 1) * value_rank] @ value_basis[h].astype(mx.float32).T for h in range(vh)],
        axis=1,
    )
    w_res = w_out - w_full_approx
    w_res_m = w_res * f_sqrt[:, None] if f_sqrt is not None else w_res
    m_rem = w_res_m.T @ w_res_m

    mean = mx.sum(x * weights[:, None], axis=0)
    first = int(mx.argmax(mx.sum((x - mean) ** 2, axis=1) * weights).item())
    centers = [x[first]]
    nearest = mx.sum((x - centers[0]) ** 2, axis=1)
    for _ in range(1, chart_count):
        chosen = int(mx.argmax(nearest * weights).item())
        centers.append(x[chosen])
        nearest = mx.minimum(nearest, mx.sum((x - centers[-1]) ** 2, axis=1))
    centers = mx.stack(centers)
    for _ in range(kmeans_iterations):
        distance = mx.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        assignment = mx.argmin(distance, axis=1)
        centers = mx.stack([
            mx.where(
                mx.sum(weights * (assignment == c)) > 1e-12,
                mx.sum(x * (weights * (assignment == c))[:, None], axis=0) / mx.maximum(mx.sum(weights * (assignment == c)), 1e-12),
                centers[c],
            )
            for c in range(chart_count)
        ])
    displacement = x[:, None, :] - centers[None, :, :]
    distance = mx.sum(displacement ** 2, axis=-1)
    assignment = mx.argmin(distance, axis=1)
    global_cov = x.T @ (x * weights[:, None])
    global_scale = mx.maximum(mx.sum(mx.diag(global_cov)), 1e-8)
    bases, scales, anchors = [], [], []
    for c in range(chart_count):
        wc = weights * (assignment == c)
        mass = mx.sum(wc)
        loc = displacement[:, c, :]
        l_cov = loc.T @ (loc * wc[:, None]) / mx.maximum(mass, 1e-12) + 0.1 * global_cov
        b_c = _leading_basis(l_cov @ m_rem @ l_cov, chart_rank, backend)
        bases.append(b_c)
        sc = mx.sum(distance[:, c] * wc) / mx.maximum(mass, 1e-12)
        scales.append(mx.sqrt(mx.maximum(sc, global_scale * 0.01)))
        proj_perp = mx.eye(d_ctx) - b_c @ b_c.T
        m_rem = proj_perp @ m_rem @ proj_perp
        g0 = (centers[c] @ w_res.T)[None, :]
        g1 = (w_res @ b_c).T
        anchors.append(mx.concatenate([g0, g1], axis=0)[:generator_rank])
    bases, scales = mx.stack(bases), mx.stack(scales)
    anchor_dec = mx.concatenate(anchors, axis=0)
    encoders = mx.broadcast_to(mx.eye(chart_rank + 1)[:, :generator_rank], (chart_count, chart_rank + 1, generator_rank))
    membership = mx.softmax(-0.5 * distance / (scales[None, :] ** 2 * temperature), axis=-1)
    coordinates = mx.einsum("nch,chr->ncr", displacement, bases)
    augmented = mx.concatenate((mx.ones((n, chart_count, 1)), coordinates), axis=-1)
    features = (membership[:, :, None] * mx.einsum("ncr,crg->ncg", augmented, encoders)).reshape((n, -1))
    decoded = anchored_ridge(
        features, residual, row_weights=weights, anchor=anchor_dec, relative_ridge=max(ridge, 0.05), solver=solver
    ).reshape((chart_count, generator_rank, d_out))
    for k_name, val in (
        ("chart_centers", centers),
        ("chart_bases", bases),
        ("chart_distance_scales", scales),
        ("local_generator_encoders", encoders),
        ("chart_mode_decoders", decoded),
    ):
        updates[prefix + k_name] = val.astype(deployment_dtype)
    mx.eval(updates)

    y_chart = y_base + features @ decoded.reshape((-1, d_out))
    err_base = mx.sqrt(mx.sum((y_base - y_exact) ** 2) / mx.maximum(mx.sum(y_exact ** 2), 1e-12))
    err_chart = mx.sqrt(mx.sum((y_chart - y_exact) ** 2) / mx.maximum(mx.sum(y_exact ** 2), 1e-12))
    fitted = runtime.with_parameters(
        updates,
        layer_overrides={layer_index: {"deltanet": {"value_rank": value_rank, "temperature": temperature}}},
    )
    return MLXFitResult(fitted, updates, {
        "kind": "per_head_value_fiber_and_deflated_chart_generator_deltanet",
        "solver": solver,
        "capture_rows": n,
        "value_rank": value_rank,
        "chart_count": chart_count,
        "chart_rank": chart_rank,
        "generator_rank": generator_rank,
        "base_relative_error": float(err_base.item()),
        "chart_relative_error": float(err_chart.item()),
        "deployment_dtype": (f"quantized_{q_bits}bit_gs{q_gs}_{q_mode}" if quantized else str(deployment_dtype)),
        "heldout_confirmation": False,
        "mlx_enable_tf32": os.environ.get("MLX_ENABLE_TF32", "backend_default"),
    })


def fit_coalesced_deltanet(
    runtime: Any,
    layer_index: int,
    captures: Mapping[str, Any],
    *,
    transport_source_layer: int | None = None,
    coalesce_mlp: bool = False,
    energy_skip_quantile: float | None = None,
    transport_rank: int = 64,
    chart_count: int = 4,
    chart_rank: int = 16,
    generator_rank: int | None = None,
    fisher_diagonal: Mapping[str, Any] | None = None,
    teacher_captures: Mapping[str, Any] | None = None,
    drift_gain: float = 1.0,
    row_weights: Any = None,
    relative_ridge: float = 0.05,
    temperature: float = 1.0,
    kmeans_iterations: int = 6,
    solver: str = "mlx",
) -> MLXFitResult:
    """Physically bypass a GatedDeltaNet block (or full DeltaNet+MLP layer) via a Chart+Generator Supernode.

    Removes ``qkv_weight``, ``z_weight``, ``conv_weight``, ``A_log``, ``dt_bias``,
    ``norm_weight``, ``output_decoder_weight``, and ``carrier_basis`` from the layer
    (and ``gate_weight``, ``up_weight``, ``down_weight`` when ``coalesce_mlp=True``),
    so the recurrence, convolution, and dense projections are completely skipped at
    runtime and replaced by a cross-layer transport basis + ``chart_count`` local
    chart generators.
    """
    mx = _mx()
    ridge = _positive(relative_ridge, "relative_ridge")
    temperature = _positive(temperature, "temperature")
    _rank(kmeans_iterations, 10_000, "kmeans_iterations")
    if not 0 <= layer_index < len(runtime.layers) or "deltanet" not in runtime.layers[layer_index]:
        raise ValueError("coalesced deltanet fitting requires a deltanet layer index")
    if transport_source_layer is not None and (
        not 0 <= transport_source_layer < layer_index
        or "deltanet" not in runtime.layers[transport_source_layer]
    ):
        raise ValueError("transport_source_layer must be an earlier deltanet layer index")
    prefix = f"deltanet.{layer_index}."
    p = runtime.parameters
    if prefix + "qkv_weight" not in p:
        raise ValueError("deltanet layer is already coalesced")
    deployment_dtype = p.get(prefix + "qkv_weight.scales", p[prefix + "qkv_weight"]).dtype

    n_cur = _rows(captures[prefix + "normalized"], "normalized inputs")
    y_target = _rows(captures[prefix + "delta"], "deltanet delta")
    if coalesce_mlp:
        y_target = y_target + _rows(captures[f"mlp.{layer_index}.delta"], "mlp delta")
    target_sites = (prefix + "delta", f"mlp.{layer_index}.delta") if coalesce_mlp else (prefix + "delta",)
    y_target = _compensated_target(
        y_target,
        input_site=prefix + "input",
        target_site=target_sites,
        captures=captures,
        teacher_captures=teacher_captures,
        drift_gain=drift_gain,
    )
    n, d_hidden = n_cur.shape
    _rank(transport_rank, min(n, d_hidden), "transport_rank")
    _rank(chart_count, n, "chart_count")
    _rank(chart_rank, d_hidden, "chart_rank")
    generator_rank = chart_rank + 1 if generator_rank is None else generator_rank
    _rank(generator_rank, chart_rank + 1, "generator_rank")
    weights = _weights(row_weights, n)

    f_sqrt = None
    if fisher_diagonal is not None:
        f_key = f"mlp.{layer_index}.output" if (coalesce_mlp and f"mlp.{layer_index}.output" in fisher_diagonal) else prefix + "output"
        if f_key in fisher_diagonal:
            f_vec = mx.maximum(mx.array(fisher_diagonal[f_key], dtype=mx.float32), 1e-12)
            f_sqrt = mx.sqrt(f_vec / mx.maximum(mx.mean(f_vec), 1e-12))[None, :]

    y_weighted = y_target * f_sqrt if f_sqrt is not None else y_target
    y_norm = y_weighted / mx.maximum(mx.sqrt(mx.sum(y_weighted * y_weighted, axis=1, keepdims=True)), 1e-6)
    y_norm_w = y_norm * mx.sqrt(weights)[:, None]
    gram_n = np.asarray(y_norm_w @ y_norm_w.T, dtype=np.float64)
    _, vecs = np.linalg.eigh(gram_n)
    u_top = mx.array(vecs[:, -transport_rank:][:, ::-1].astype(np.float32))

    b_cur_q, _ = np.linalg.qr(np.asarray((n_cur * mx.sqrt(weights)[:, None]).T @ u_top, dtype=np.float64), mode="reduced")
    b_cur = mx.array(b_cur_q[:, :transport_rank].astype(np.float32))
    z_parts = []
    updates = {}
    if transport_source_layer is not None:
        ctx_prev = _rows(captures[f"deltanet.{transport_source_layer}.context"], "source deltanet context")
        b_ctx_q, _ = np.linalg.qr(np.asarray((ctx_prev * mx.sqrt(weights)[:, None]).T @ u_top, dtype=np.float64), mode="reduced")
        b_ctx = mx.array(b_ctx_q[:, :transport_rank].astype(np.float32))
        z_parts.append(ctx_prev @ b_ctx)
        updates[prefix + "transport_context_basis"] = b_ctx.astype(deployment_dtype)
    z_parts.append(n_cur @ b_cur)
    updates[prefix + "transport_input_basis"] = b_cur.astype(deployment_dtype)
    z_lin = mx.concatenate(z_parts, axis=1) if len(z_parts) > 1 else z_parts[0]
    dec_lin = anchored_ridge(z_lin, y_target, row_weights=weights, relative_ridge=ridge, solver=solver)
    y_base = z_lin @ dec_lin
    residual = y_target - y_base

    # Outlier-guarded medoid / 95th-percentile k-means++ seeding so no chart
    # collapses onto a singleton BOS/formatting outlier spike.
    mean = mx.sum(n_cur * weights[:, None], axis=0)
    d0_np = np.asarray(mx.sum((n_cur - mean) ** 2, axis=1), dtype=np.float64)
    w_np = np.asarray(weights, dtype=np.float64)
    med_r = float(np.median(d0_np))
    first = int(np.argmin(np.abs(d0_np - med_r)))
    centers = [n_cur[first]]
    nearest = mx.sum((n_cur - centers[0]) ** 2, axis=1)
    for _ in range(1, chart_count):
        near_np = np.asarray(nearest, dtype=np.float64)
        cap = float(np.quantile(near_np, 0.95)) if n >= 20 else float(np.max(near_np))
        capped = np.minimum(near_np, cap) - 1e-6 * np.maximum(near_np - cap, 0.0)
        chosen = int(np.argmax(capped * w_np))
        centers.append(n_cur[chosen])
        nearest = mx.minimum(nearest, mx.sum((n_cur - centers[-1]) ** 2, axis=1))
    centers = mx.stack(centers)
    for _ in range(kmeans_iterations):
        distance = mx.sum((n_cur[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        assignment = mx.argmin(distance, axis=1)
        centers = mx.stack([
            mx.where(
                mx.sum(weights * (assignment == c)) > 1e-12,
                mx.sum(n_cur * (weights * (assignment == c))[:, None], axis=0) / mx.maximum(mx.sum(weights * (assignment == c)), 1e-12),
                centers[c],
            )
            for c in range(chart_count)
        ])
    displacement = n_cur[:, None, :] - centers[None, :, :]
    distance = mx.sum(displacement ** 2, axis=-1)
    assignment = mx.argmin(distance, axis=1)

    # Pooled margin-calibrated chart scale: sharing a common sigma across charts
    # cancels ||n_perp||^2 (all orthogonal nuisance dimensions) identically in
    # softmax while calibrating median nearest-competitor log-odds to O(1).
    dist_np = np.asarray(distance, dtype=np.float64)
    if chart_count > 1:
        d_sorted = np.sort(dist_np, axis=1)
        margins = d_sorted[:, 1] - d_sorted[:, 0]
        med_margin = max(float(np.median(margins)), 1e-4)
        min_var = max(float(np.sum(d_sorted[:, 0] * w_np)) / max(d_hidden, 1), 1e-4)
        pooled_sigma = math.sqrt(max(med_margin / 4.0, min_var))
        scales = mx.full((chart_count,), pooled_sigma, dtype=mx.float32)
    else:
        within_var = max(float(np.sum(dist_np[:, 0] * w_np)) / max(d_hidden, 1), 1e-4)
        scales = mx.array([math.sqrt(within_var)], dtype=mx.float32)

    # Per-chart local deflated residual-pullback tangent bases (aligned to each
    # cluster's own displacement-to-residual cross-covariance).
    cur_res = residual * f_sqrt if f_sqrt is not None else residual
    n_cur_np = np.asarray(n_cur, dtype=np.float64)
    global_u, _, _ = np.linalg.svd((n_cur_np - n_cur_np.mean(axis=0)).T, full_matrices=False)
    chart_bases = []
    for c in range(chart_count):
        wc = 0.95 * weights * (assignment == c) + (0.05 / chart_count) * weights
        wc_norm = wc / mx.maximum(mx.sum(wc), 1e-12)
        loc_c = displacement[:, c, :]
        res_mean = mx.sum(cur_res * wc_norm[:, None], axis=0, keepdims=True)
        res_c = cur_res - res_mean
        res_c_norm = res_c / mx.maximum(mx.sqrt(mx.sum(res_c * res_c, axis=1, keepdims=True)), 1e-6)
        sqrt_wc = mx.sqrt(wc_norm)[:, None]
        res_cw = res_c_norm * sqrt_wc
        gram_c = np.asarray(res_cw @ res_cw.T, dtype=np.float64)
        _, vecs_c = np.linalg.eigh(gram_c)
        k_c = min(chart_rank, n)
        u_c = mx.array(vecs_c[:, -k_c:][:, ::-1].astype(np.float32))
        pull_c = np.asarray((loc_c * sqrt_wc).T @ u_c, dtype=np.float64)
        q_c, _ = np.linalg.qr(pull_c, mode="reduced")
        if q_c.shape[1] < chart_rank:
            need_pad = chart_rank - q_c.shape[1]
            pad_cols = global_u[:, :need_pad] if global_u.shape[1] >= need_pad else np.eye(d_hidden, need_pad, dtype=np.float64)
            q_c, _ = np.linalg.qr(np.concatenate([q_c, pad_cols], axis=1), mode="reduced")
        b_c = mx.array(q_c[:, :chart_rank].astype(np.float32))
        chart_bases.append(b_c)
        # Deflate residual explained by chart c on its basin so overlapping charts specialize.
        coords_c = loc_c @ b_c
        dec_c = anchored_ridge(coords_c, cur_res, row_weights=wc_norm, relative_ridge=max(ridge, 0.1), solver=solver)
        cur_res = cur_res - (assignment == c).astype(mx.float32)[:, None] * (coords_c @ dec_c)
    bases = mx.stack(chart_bases, axis=0)

    encoders = mx.broadcast_to(mx.eye(chart_rank + 1)[:, :generator_rank], (chart_count, chart_rank + 1, generator_rank))
    neg_e = -0.5 * distance / (scales[None, :] ** 2 * temperature)
    membership = mx.softmax(neg_e, axis=-1)
    coordinates = mx.einsum("nch,chr->ncr", displacement, bases)
    augmented = mx.concatenate((mx.ones((n, chart_count, 1)), coordinates), axis=-1)
    features = (membership[:, :, None] * mx.einsum("ncr,crg->ncg", augmented, encoders)).reshape((n, -1))

    fit_weights = weights
    in_basin_mask = None
    if energy_skip_quantile is not None:
        q_val = _positive(energy_skip_quantile, "energy_skip_quantile")
        if q_val > 1.0:
            raise ValueError("energy_skip_quantile must lie in (0, 1]")
        free_e = np.asarray(-mx.logsumexp(neg_e, axis=-1), dtype=np.float64)
        thr = float(np.quantile(free_e, q_val))
        updates[prefix + "energy_threshold"] = mx.array(thr, dtype=mx.float32)
        in_basin_mask = free_e <= thr
        # Refit transport subspace + decoders strictly on the in-basin tokens that
        # actually execute the supernode at runtime (anchored_ridge regularizes).
        if int(np.sum(in_basin_mask)) >= transport_rank and not np.all(in_basin_mask):
            basin_w = np.where(in_basin_mask, 1.0, 0.0).astype(np.float32)
            fit_weights = _weights(weights * mx.array(basin_w), n)
            sqrt_fw = mx.sqrt(fit_weights)[:, None]
            y_norm_b = y_norm * sqrt_fw
            gram_b = np.asarray(y_norm_b @ y_norm_b.T, dtype=np.float64)
            _, vecs_b = np.linalg.eigh(gram_b)
            u_top_b = mx.array(vecs_b[:, -transport_rank:][:, ::-1].astype(np.float32))
            b_cur_qb, _ = np.linalg.qr(
                np.asarray((n_cur * sqrt_fw).T @ u_top_b, dtype=np.float64), mode="reduced"
            )
            b_cur = mx.array(b_cur_qb[:, :transport_rank].astype(np.float32))
            updates[prefix + "transport_input_basis"] = b_cur.astype(deployment_dtype)
            z_parts_b = []
            if transport_source_layer is not None:
                b_ctx_qb, _ = np.linalg.qr(
                    np.asarray((ctx_prev * sqrt_fw).T @ u_top_b, dtype=np.float64), mode="reduced"
                )
                b_ctx = mx.array(b_ctx_qb[:, :transport_rank].astype(np.float32))
                updates[prefix + "transport_context_basis"] = b_ctx.astype(deployment_dtype)
                z_parts_b.append(ctx_prev @ b_ctx)
            z_parts_b.append(n_cur @ b_cur)
            z_lin = mx.concatenate(z_parts_b, axis=1) if len(z_parts_b) > 1 else z_parts_b[0]
            dec_lin = anchored_ridge(z_lin, y_target, row_weights=fit_weights, relative_ridge=ridge, solver=solver)
            y_base = z_lin @ dec_lin
            residual = y_target - y_base
        remove = ()
    else:
        remove = [
            k for k in p
            if k.startswith(prefix) and k not in {prefix + "input_norm_weight", prefix + "output_norm_weight"}
        ]
        if coalesce_mlp:
            mlp_prefix = f"mlp.{layer_index}."
            remove.extend(k for k in p if k.startswith(mlp_prefix))

    updates[prefix + "transport_decoder"] = dec_lin.astype(deployment_dtype)
    decoded = anchored_ridge(
        features, residual, row_weights=fit_weights, relative_ridge=max(ridge, 0.1), solver=solver
    ).reshape((chart_count, generator_rank, d_hidden))
    for k_name, val in (
        ("chart_centers", centers),
        ("chart_bases", bases),
        ("chart_distance_scales", scales),
        ("local_generator_encoders", encoders),
        ("chart_mode_decoders", decoded),
    ):
        updates[prefix + k_name] = val.astype(deployment_dtype)
    mx.eval(updates)
    override = {"temperature": temperature, "coalesced_mlp": bool(coalesce_mlp)}
    if transport_source_layer is not None:
        override["transport_source_layer"] = int(transport_source_layer)
    fitted = runtime.with_parameters(
        updates,
        remove=tuple(remove),
        layer_overrides={layer_index: {"deltanet": override}},
    )
    y_chart = y_base + features @ decoded.reshape((-1, d_hidden))
    err = mx.sqrt(mx.sum((y_chart - y_target) ** 2) / mx.maximum(mx.sum(y_target ** 2), 1e-12))
    memb_np = np.maximum(np.asarray(membership, dtype=np.float64), 1e-12)
    norm_ent = float(
        np.mean(-np.sum(memb_np * np.log(memb_np), axis=-1)) / max(math.log(max(chart_count, 2)), 1e-12)
    ) if chart_count > 1 else 0.0
    in_basin_err = float(err.item())
    if in_basin_mask is not None and np.any(in_basin_mask):
        diff_np = np.asarray(y_chart - y_target, dtype=np.float64)[in_basin_mask]
        targ_np = np.asarray(y_target, dtype=np.float64)[in_basin_mask]
        in_basin_err = float(np.sqrt(np.sum(diff_np ** 2) / max(float(np.sum(targ_np ** 2)), 1e-12)))
    return MLXFitResult(fitted, updates, {
        "kind": "coalesced_chart_transport_supernode",
        "solver": solver,
        "capture_rows": n,
        "transport_source_layer": transport_source_layer,
        "coalesce_mlp": bool(coalesce_mlp),
        "energy_skip_quantile": energy_skip_quantile,
        "transport_rank": transport_rank,
        "chart_count": chart_count,
        "chart_rank": chart_rank,
        "generator_rank": generator_rank,
        "relative_error": float(err.item()),
        "in_basin_relative_error": in_basin_err,
        "chart_routing_normalized_entropy": norm_ent,
        "deployment_dtype": str(deployment_dtype),
        "heldout_confirmation": False,
        "mlx_enable_tf32": os.environ.get("MLX_ENABLE_TF32", "backend_default"),
    })


def fit_deltanet_carrier_basis(
    runtime: Any,
    layer_index: int,
    captures: Mapping[str, Any],
    *,
    carrier_rank: int,
    fisher_diagonal: Mapping[str, Any] | None = None,
    row_weights: Any = None,
    relative_ridge: float = 1e-4,
    solver: str = "mlx",
) -> MLXFitResult:
    """Compress the GatedDeltaNet recurrent carrier S along its key/query axis (Play 2).

    Because every operation on the Dk axis of ``S in R^{B x Hv x Dv x Dk}`` is a
    linear contraction with ``k`` or ``q`` and decay ``g`` is scalar per V-head,
    an orthonormal basis ``U_h in R^{Dk x r}`` per K-head group commutes with the
    entire recurrence. Projecting ``q_tilde = q @ U_h`` and ``k_tilde = k @ U_h``
    runs the recurrent state natively in ``R^{B x Hv x Dv x r}``.
    """
    mx = _mx()
    backend = _Solver(solver)
    ridge = _positive(relative_ridge, "relative_ridge", zero=True)
    if not 0 <= layer_index < len(runtime.layers) or "deltanet" not in runtime.layers[layer_index]:
        raise ValueError("carrier basis fitting requires a deltanet layer index")
    prefix = f"deltanet.{layer_index}."
    p = runtime.parameters
    if prefix + "carrier_basis" in p:
        raise ValueError("carrier basis fitting requires an unreduced deltanet carrier")
    dc = runtime.layers[layer_index]["deltanet"]
    kh = int(dc["key_heads"])
    kd = int(dc["key_head_dimension"])
    _rank(carrier_rank, kd, "carrier_rank")
    q_rows = _rows(captures[prefix + "q"], "deltanet q")
    k_rows = _rows(captures[prefix + "k"], "deltanet k")
    if q_rows.shape != k_rows.shape or q_rows.shape[1] != kh * kd:
        raise ValueError("deltanet q/k capture shapes must match [rows, key_heads * key_head_dimension]")
    weights = _weights(row_weights, q_rows.shape[0])
    q = q_rows.reshape((-1, kh, kd))
    k = k_rows.reshape((-1, kh, kd))
    # Lift q = kd^{-1/2} q_hat onto the unit sphere matching ||k||_2 = 1 so q
    # and k covariances and Fisher pullbacks live in identical dimensionless units.
    q_unit = q * math.sqrt(float(kd))
    fq_unit = fk = None
    if fisher_diagonal is not None:
        if prefix + "q" in fisher_diagonal:
            fq_unit = mx.maximum(
                mx.array(fisher_diagonal[prefix + "q"], dtype=mx.float32).reshape((kh, kd)) / float(kd),
                1e-12,
            )
        if prefix + "k" in fisher_diagonal:
            fk = mx.maximum(mx.array(fisher_diagonal[prefix + "k"], dtype=mx.float32).reshape((kh, kd)), 1e-12)

    bases = []
    retained_num = 0.0
    retained_den = 0.0
    for h in range(kh):
        qh_rows, kh_rows = q_unit[:, h, :], k[:, h, :]
        cov_q = qh_rows.T @ (qh_rows * weights[:, None])
        cov_k = kh_rows.T @ (kh_rows * weights[:, None])
        cov = cov_q + cov_k
        if fq_unit is not None or fk is not None:
            wq_raw = fq_unit[h] if fq_unit is not None else (fk[h] if fk is not None else mx.ones((kd,), dtype=mx.float32))
            wk_raw = fk[h] if fk is not None else (fq_unit[h] if fq_unit is not None else mx.ones((kd,), dtype=mx.float32))
            joint_mean = mx.maximum(0.5 * (mx.mean(wq_raw) + mx.mean(wk_raw)), 1e-12)
            wq = wq_raw / joint_mean
            wk = wk_raw / joint_mean
        else:
            wq = mx.ones((kd,), dtype=mx.float32)
            wk = mx.ones((kd,), dtype=mx.float32)
        # Guaranteed-PSD joint pullback + symmetric readout cross-Gram (q_hat <-> k).
        cq_w = cov_q * mx.sqrt(wq)[None, :]
        ck_w = cov_k * mx.sqrt(wk)[None, :]
        sum_w = cq_w + ck_w
        gram = 0.5 * (sum_w @ sum_w.T + cq_w @ cq_w.T + ck_w @ ck_w.T)
        if ridge > 0:
            gram = gram + ridge * mx.maximum(mx.sum(mx.diag(gram)) / kd, 1e-12) * mx.eye(kd)
        u_h = _leading_basis(gram, carrier_rank, backend)
        bases.append(u_h)
        total_e = float(mx.sum(mx.diag(cov)).item())
        kept_e = float(mx.sum(mx.diag(u_h.T @ cov @ u_h)).item())
        retained_num += kept_e
        retained_den += max(total_e, 1e-12)

    deployment_dtype = p.get(prefix + "qkv_weight.scales", p[prefix + "qkv_weight"]).dtype
    carrier_basis = mx.stack(bases, axis=0).astype(deployment_dtype)
    mx.eval(carrier_basis)
    updates = {prefix + "carrier_basis": carrier_basis}
    updated_runtime = runtime.with_parameters(
        updates,
        layer_overrides={layer_index: {"deltanet": {"carrier_rank": carrier_rank}}},
    )
    return MLXFitResult(updated_runtime, updates, {
        "kind": "fisher_weighted_deltanet_carrier_basis" if (fq_unit is not None or fk is not None) else "second_moment_deltanet_carrier_basis",
        "solver": solver,
        "capture_rows": int(q_rows.shape[0]),
        "key_heads": kh,
        "full_carrier_dimension": kd,
        "carrier_rank": carrier_rank,
        "compression_ratio": float(carrier_rank / kd),
        "retained_energy_fraction": float(retained_num / max(retained_den, 1e-12)),
        "fisher_weighted": bool(fq_unit is not None or fk is not None),
        "deployment_dtype": str(deployment_dtype),
        "heldout_confirmation": False,
        "mlx_enable_tf32": os.environ.get("MLX_ENABLE_TF32", "backend_default"),
    })


def _swiglu_euler_jacobian_prior(runtime: Any, prefix: str, x: Any, weights: Any):
    """Homogeneous degree-2 Euler Jacobian prior for a source SwiGLU MLP."""
    mx = _mx()
    keys = (prefix + "gate_weight", prefix + "up_weight", prefix + "down_weight")
    if any(key not in runtime.parameters for key in keys):
        return None
    w_gate, w_up, w_down = (runtime.parameters[key].astype(mx.float32) for key in keys)
    g = x @ w_gate.T
    u = x @ w_up.T
    sig = mx.sigmoid(g)
    silu = g * sig
    silu_grad = sig * (1.0 + g * (1.0 - sig))
    mean_grad_u = mx.sum((silu_grad * u) * weights[:, None], axis=0)
    mean_silu = mx.sum(silu * weights[:, None], axis=0)
    prior = 0.5 * (w_down @ (mean_grad_u[:, None] * w_gate + mean_silu[:, None] * w_up))
    mx.eval(prior)
    return prior


def _inverse_target_norm_row_weights(y: Any):
    """Bound outlier-token leverage via clipped inverse squared target norm."""
    mx = _mx()
    s_sq = np.mean(np.asarray(y, dtype=np.float64) ** 2, axis=1)
    median = float(np.median(s_sq))
    clipped = np.clip(median / np.maximum(s_sq, 1e-4), 0.05, 5.0).astype(np.float32)
    return mx.array(clipped)


def fit_chart_mlp(
    runtime: Any,
    layer_index: int,
    captures: Mapping[str, Any],
    *,
    chart_count: int = 4,
    chart_rank: int = 16,
    generator_rank: int | None = None,
    teacher_captures: Mapping[str, Any] | None = None,
    drift_gain: float = 1.0,
    row_weights: Any = None,
    relative_ridge: float = 0.01,
    temperature: float = 1.0,
    kmeans_iterations: int = 8,
    euler_jacobian_anchor: bool = True,
    center_intercept: bool = True,
    inverse_target_norm_weights: bool = True,
    solver: str = "mlx",
) -> MLXFitResult:
    """Fit affine + local chart residuals to real Qwen MLP operator captures.

    Charts emit hidden-space deltas directly; no dense identity decoder is
    allocated. Geometry and regression use only the supplied calibration rows
    and the layer's own source weights when available. Input centers are
    weighted k-means, bases are local activation covariance. When source
    SwiGLU weights are present and ``euler_jacobian_anchor`` is enabled, the
    centered affine base is anchored to the degree-2 Euler Jacobian prior
    ``0.5 * E[J(x)]`` rather than shrinking unexcited directions toward zero.
    Supplying Fisher row weights makes the regression Fisher-row-weighted; this
    function does not mislabel activation PCA as a Fisher eigenspace.
    Solves use float32/reference precision; exports retain the source MLP dtype.
    """
    mx = _mx()
    backend = _Solver(solver)
    _positive(relative_ridge, "relative_ridge")
    temperature = _positive(temperature, "temperature")
    _rank(kmeans_iterations, 10_000, "kmeans_iterations")
    prefix = f"mlp.{layer_index}."
    _require_no_incident_transports(runtime, prefix[:-1])
    source_weight = next(runtime.parameters[prefix + key] for key in ("affine_weight", "gate_weight") if prefix + key in runtime.parameters)
    deployment_dtype = source_weight.dtype
    x, y_raw = _rows(captures[prefix + "normalized"], "MLP inputs"), _rows(captures[prefix + "output"], "MLP targets")
    if runtime.layers[layer_index]["mlp"].get("output_norm", {}).get("kind") == "identity":
        y = _compensated_target(
            y_raw, input_site=prefix + "input", target_site=prefix + "output",
            captures=captures, teacher_captures=teacher_captures, drift_gain=drift_gain,
        )
    else:
        y = y_raw
    if x.shape != y.shape:
        raise ValueError("Qwen MLP input/output captures must align in hidden space")
    n, hidden = x.shape
    _rank(chart_count, n, "chart_count")
    _rank(chart_rank, hidden, "chart_rank")
    generator_rank = chart_rank + 1 if generator_rank is None else generator_rank
    _rank(generator_rank, chart_rank + 1, "generator_rank")
    effective_row_weights = (
        _inverse_target_norm_row_weights(y)
        if row_weights is None and inverse_target_norm_weights
        else row_weights
    )
    weights = _weights(effective_row_weights, n)
    # Deterministic farthest-point seeds, with weighted mean as first reference.
    mean = mx.sum(x * weights[:, None], axis=0)
    first = int(mx.argmax(mx.sum((x - mean) ** 2, axis=1) * weights).item())
    centers = [x[first]]
    nearest = mx.sum((x - centers[0]) ** 2, axis=1)
    for _ in range(1, chart_count):
        chosen = int(mx.argmax(nearest * weights).item())
        centers.append(x[chosen])
        nearest = mx.minimum(nearest, mx.sum((x - centers[-1]) ** 2, axis=1))
    centers = mx.stack(centers)
    for _ in range(kmeans_iterations):
        distance = mx.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        assignment = mx.argmin(distance, axis=1)
        updated = []
        for c in range(chart_count):
            wc = weights * (assignment == c)
            mass = mx.sum(wc)
            updated.append(mx.where(mass > 1e-12, mx.sum(x * wc[:, None], axis=0) / mx.maximum(mass, 1e-12), centers[c]))
        centers = mx.stack(updated)
    displacement = x[:, None, :] - centers[None, :, :]
    distance = mx.sum(displacement ** 2, axis=-1)
    assignment = mx.argmin(distance, axis=1)
    global_moments = weighted_moments(x, weights)
    global_scale = mx.maximum(mx.sum(mx.diag(global_moments.covariance)), 1e-8)
    scales, bases = [], []
    for c in range(chart_count):
        wc = weights * (assignment == c)
        mass = mx.sum(wc)
        local = displacement[:, c, :]
        local_cov = local.T @ (local * wc[:, None]) / mx.maximum(mass, 1e-12)
        # Empty or tiny charts retain a global covariance prior.
        local_cov = local_cov + 0.05 * global_moments.covariance
        bases.append(_leading_basis(local_cov, chart_rank, backend))
        scale = mx.sum(distance[:, c] * wc) / mx.maximum(mass, 1e-12)
        scales.append(mx.sqrt(mx.maximum(scale, global_scale * 0.01)))
    bases, scales = mx.stack(bases), mx.stack(scales)
    membership = mx.softmax(-0.5 * distance / (scales[None, :] ** 2 * temperature), axis=-1)
    coordinates = mx.einsum("nch,chr->ncr", displacement, bases)
    augmented = mx.concatenate((mx.ones((n, chart_count, 1)), coordinates), axis=-1)
    encoders = mx.broadcast_to(mx.eye(chart_rank + 1)[:, :generator_rank], (chart_count, chart_rank + 1, generator_rank))
    features = (membership[:, :, None] * mx.einsum("ncr,crg->ncg", augmented, encoders)).reshape((n, -1))
    euler_prior = _swiglu_euler_jacobian_prior(runtime, prefix, x, weights) if euler_jacobian_anchor else None
    if center_intercept:
        x_mean = mx.sum(x * weights[:, None], axis=0)
        y_mean = mx.sum(y * weights[:, None], axis=0)
        affine_linear = anchored_ridge(
            x - x_mean,
            y - y_mean,
            row_weights=weights,
            anchor=None if euler_prior is None else euler_prior.T,
            relative_ridge=relative_ridge,
            solver=solver,
        )
        affine_weight = affine_linear.T
        affine_bias = y_mean - x_mean @ affine_linear
        residual = y - (x @ affine_linear + affine_bias)
    else:
        affine_features = mx.concatenate((x, mx.ones((n, 1))), axis=1)
        affine_anchor = (
            None
            if euler_prior is None
            else mx.concatenate((euler_prior.T, mx.zeros((1, hidden))), axis=0)
        )
        affine = anchored_ridge(
            affine_features,
            y,
            row_weights=weights,
            anchor=affine_anchor,
            relative_ridge=relative_ridge,
            solver=solver,
        )
        affine_weight, affine_bias = affine[:-1].T, affine[-1]
        residual = y - affine_features @ affine
    decoded = anchored_ridge(features, residual, row_weights=weights, relative_ridge=relative_ridge, solver=solver)
    updates = {
        prefix + "chart_centers": centers, prefix + "chart_bases": bases,
        prefix + "chart_distance_scales": scales,
        prefix + "local_generator_encoders": encoders,
        prefix + "chart_mode_decoders": decoded.reshape((chart_count, generator_rank, hidden)),
        prefix + "affine_weight": affine_weight, prefix + "affine_bias": affine_bias,
    }
    updates = {name: value.astype(deployment_dtype) for name, value in updates.items()}
    mx.eval(updates)
    remove = tuple(prefix + key for key in ("gate_weight", "up_weight", "down_weight", "mode_decoder_weight") if prefix + key in runtime.parameters)
    fitted = runtime.with_parameters(updates, remove=remove, layer_overrides={layer_index: {"mlp": {"temperature": temperature}}})
    # Score the exported coefficient precision, including chart routing roundoff.
    xd = x.astype(deployment_dtype)
    displacement = xd[:, None, :] - updates[prefix + "chart_centers"]
    membership = mx.softmax(-0.5 * mx.sum(displacement ** 2, axis=-1) /
                            (updates[prefix + "chart_distance_scales"] ** 2 * temperature), axis=-1)
    coordinates = mx.einsum("nch,chr->ncr", displacement, updates[prefix + "chart_bases"])
    augmented = mx.concatenate((mx.ones_like(coordinates[..., :1]), coordinates), axis=-1)
    packet = membership[..., None] * mx.einsum("ncr,crg->ncg", augmented, updates[prefix + "local_generator_encoders"])
    prediction = (xd @ updates[prefix + "affine_weight"].T + updates[prefix + "affine_bias"] +
                  mx.einsum("ncg,cgh->nh", packet, updates[prefix + "chart_mode_decoders"])).astype(mx.float32)
    error = mx.sqrt(mx.sum((prediction - y) ** 2) / mx.maximum(mx.sum(y ** 2), 1e-12))
    return MLXFitResult(fitted, updates, {
        "kind": "activation_chart_weighted_ridge", "solver": solver,
        "capture_rows": n, "chart_count": chart_count, "chart_rank": chart_rank,
        "generator_rank": generator_rank, "training_relative_error": float(error.item()),
        "geometry_moment_dtype": "float32",
        "factorization_dtype": "float64" if solver == "numpy_float64" else "float32",
        "regression_accumulation_dtype": "float64" if solver == "numpy_float64" else "float32",
        "deployment_dtype": str(deployment_dtype),
        "fisher_row_weights_supplied": row_weights is not None,
        "euler_jacobian_anchored": euler_prior is not None,
        "centered_intercept": bool(center_intercept),
        "inverse_target_norm_weights": bool(row_weights is None and inverse_target_norm_weights),
        "heldout_confirmation": False,
        "mlx_enable_tf32": os.environ.get("MLX_ENABLE_TF32", "backend_default"),
    })


def optimize_trajectory(
    student: Any,
    teacher: Any,
    batches: Sequence[Mapping[str, Any]],
    *,
    parameter_names: Sequence[str],
    steps: int = 20,
    learning_rate: float = 1e-3,
    anchor_weight: float = 0.0,
    fisher_diagonal: Mapping[str, Any] | None = None,
    objective: str = "terminal_mse",
    max_grad_norm: float = 1.0,
) -> MLXFitResult:
    """Optimize selected real runtime coefficients through the whole trajectory.

    Uses MLX autodiff and Adam. Teacher outputs are fixed calibration targets;
    unselected student parameters never enter optimizer state. The input runtime
    is unchanged and the best finite *training* objective is returned. No fit
    loss is presented as held-out improvement. Fisher diagonals, when supplied,
    must be measured separately and have exactly the selected parameter shapes.
    Adam masters are float32; loss evaluation and exported updates retain each
    selected parameter's original deployment dtype.
    """
    mx = _mx()
    optim = importlib.import_module("mlx.optimizers")
    _rank(steps, 1_000_000, "steps")
    learning_rate = _positive(learning_rate, "learning_rate")
    anchor_weight = _positive(anchor_weight, "anchor_weight", zero=True)
    max_grad_norm = _positive(max_grad_norm, "max_grad_norm")
    if objective not in {"terminal_mse", "teacher_kl"}:
        raise ValueError("objective must be terminal_mse or teacher_kl")
    names = tuple(parameter_names)
    if not names or len(set(names)) != len(names) or any(name not in student.parameters for name in names):
        raise ValueError("parameter_names must name unique existing student parameters")
    if not batches:
        raise ValueError("optimization requires calibration batches")
    prepared = tuple(_batch(b) for b in batches)
    current = {name: student.parameters[name].astype(mx.float32) for name in names}
    deployment_dtypes = {name: student.parameters[name].dtype for name in names}
    anchor = {name: mx.stop_gradient(value) for name, value in current.items()}
    precision = {}
    if fisher_diagonal is not None:
        if set(fisher_diagonal) != set(names):
            raise ValueError("Fisher diagonals must cover exactly selected parameters")
        for name in names:
            value = mx.array(fisher_diagonal[name], dtype=mx.float32)
            if value.shape != current[name].shape or not bool(mx.all(mx.isfinite(value) & (value >= 0)).item()):
                raise ValueError("Fisher diagonal shapes/values are invalid")
            precision[name] = value
    targets = []
    for batch in prepared:
        output = teacher(**batch, return_logits=objective == "teacher_kl")
        values = output.logits if objective == "teacher_kl" else output.hidden_states
        targets.append(mx.stop_gradient(values.astype(mx.float32)))
    mx.eval(targets)
    total_rows = sum(int(mx.sum(b["attention_mask"]).item()) for b in prepared)
    parameter_count = sum(value.size for value in current.values())

    def loss(selected):
        # Float32 optimizer masters do not change the function being evaluated.
        deployed = {name: value.astype(deployment_dtypes[name]) for name, value in selected.items()}
        merged = {**student.parameters, **deployed}
        total = mx.array(0.0)
        for batch, target in zip(prepared, targets):
            output = student(**batch, parameters=merged, return_logits=objective == "teacher_kl")
            if objective == "terminal_mse":
                per_row = mx.mean((output.hidden_states.astype(mx.float32) - target) ** 2, axis=-1)
            else:
                logits = output.logits.astype(mx.float32)
                teacher_logp = target - mx.logsumexp(target, axis=-1, keepdims=True)
                student_logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                per_row = mx.sum(mx.exp(teacher_logp) * (teacher_logp - student_logp), axis=-1)
            total = total + mx.sum(mx.where(batch["attention_mask"], per_row, 0)) / total_rows
        if anchor_weight:
            penalty = sum(mx.sum((selected[name] - anchor[name]) ** 2 * precision.get(name, 1.0)) for name in names)
            total = total + anchor_weight * penalty / parameter_count
        return total

    initial = float(loss(current).item())
    if not math.isfinite(initial):
        raise FloatingPointError("initial trajectory loss is not finite")
    best, best_loss = dict(current), initial
    history = [initial]
    optimizer = optim.Adam(learning_rate=learning_rate)
    value_and_grad = mx.value_and_grad(loss)
    for _ in range(steps):
        value, gradients = value_and_grad(current)
        norm = mx.sqrt(sum(mx.sum(g * g) for g in gradients.values()))
        mx.eval(value, norm)
        if not math.isfinite(float(value.item())) or not math.isfinite(float(norm.item())):
            raise FloatingPointError("trajectory optimization encountered nonfinite loss/gradient")
        scale = mx.minimum(1.0, max_grad_norm / mx.maximum(norm, 1e-12))
        current = optimizer.apply_gradients({name: g * scale for name, g in gradients.items()}, current)
        mx.eval(current, optimizer.state)
        candidate_loss = float(loss(current).item())
        if not math.isfinite(candidate_loss):
            raise FloatingPointError("trajectory update produced nonfinite loss")
        history.append(candidate_loss)
        if candidate_loss < best_loss:
            best, best_loss = dict(current), candidate_loss
    exported = {name: value.astype(deployment_dtypes[name]) for name, value in best.items()}
    mx.eval(exported)
    return MLXFitResult(student.with_parameters(exported), exported, {
        "kind": "mlx_autodiff_adam_trajectory", "objective": objective,
        "steps": steps, "learning_rate": learning_rate,
        "selected_parameters": list(names), "selected_scalar_count": parameter_count,
        "initial_training_loss": initial, "best_training_loss": best_loss,
        "training_loss_history": history, "anchor_weight": anchor_weight,
        "fisher_precision_supplied": fisher_diagonal is not None,
        "optimizer_master_dtype": "float32",
        "deployment_dtypes": {name: str(dtype) for name, dtype in deployment_dtypes.items()},
        "heldout_confirmation": False,
        "mlx_enable_tf32": os.environ.get("MLX_ENABLE_TF32", "backend_default"),
    })


def _resolve_fisher_diagonal(
    runtime: Any,
    batches: Sequence[Mapping[str, Any]],
    sites: Sequence[str],
    *,
    fisher_estimator: str,
    fisher_max_tokens: int,
    fisher_probes: int,
):
    if fisher_estimator == "hutchinson":
        return capture_hutchinson_model_fisher(runtime, batches, sites, num_probes=fisher_probes)["diagonal"]
    if fisher_estimator == "empirical":
        return capture_empirical_token_fisher(runtime, batches, sites, max_tokens=fisher_max_tokens)["diagonal"]
    raise ValueError("fisher_estimator must be 'hutchinson' or 'empirical'")


def allocate_waterfill_attention_ranks(
    runtime: Any,
    batches: Sequence[Mapping[str, Any]],
    *,
    target_scalars_removed: int,
    layer_indices: Sequence[int] | None = None,
    rank_step: int = 1,
    min_rank: int = 1,
    fisher_max_tokens: int = 32,
    fisher_estimator: str = "hutchinson",
    fisher_probes: int = 8,
) -> dict[str, Any]:
    """Allocate per-layer (input_rank, output_rank) via KKT Fisher water-filling.

    Solves the Lagrangian rate-distortion allocation across all selected
    attention bottlenecks:
        min_{r_{in,l}, r_{out,l}} sum_l Omega_l (D_{in,l}(r_{in,l}) + D_{out,l}(r_{out,l}))
                                  - mu * sum_l Delta_S_l(r_{in,l}, r_{out,l})
    where Omega_l = E[a_l^T F_l a_l] is the scale-invariant Pullback-Fisher
    energy of layer l's attention output, including the unfactored exact
    endpoint (0 distortion, 0 scalars removed) for each side.
    """
    mx = _mx()
    _rank(target_scalars_removed, 2**31 - 1, "target_scalars_removed")
    _rank(rank_step, 2048, "rank_step")
    _rank(min_rank, 2048, "min_rank")
    indices = tuple(range(len(runtime.layers)) if layer_indices is None else layer_indices)
    if not indices or len(set(indices)) != len(indices):
        raise ValueError("layer_indices must name unique existing layers")
    prefixes = [
        f"deltanet.{l}." if "deltanet" in runtime.layers[l] else f"attention.{l}."
        for l in indices
    ]
    out_sites = [p + "output" for p in prefixes]
    in_sites = [p + "normalized" for p in prefixes]
    ctx_sites = [p + "context" for p in prefixes]
    captures = capture_runtime_rows(runtime, batches, out_sites + in_sites + ctx_sites)
    fisher_diag = _resolve_fisher_diagonal(
        runtime, batches, out_sites,
        fisher_estimator=fisher_estimator, fisher_max_tokens=fisher_max_tokens, fisher_probes=fisher_probes,
    )

    layer_specs = {}
    for l, prefix in zip(indices, prefixes):
        p = runtime.parameters
        if prefix + "input_basis" in p or prefix + "output_encoder_weight" in p:
            raise ValueError("water-filling requires exact source attention layers")
        y = np.asarray(captures[prefix + "output"].astype(mx.float32), dtype=np.float64)
        f_diag = np.asarray(fisher_diag[prefix + "output"].astype(mx.float32), dtype=np.float64)
        omega = max(float(np.mean(np.sum((y * y) * f_diag[None, :], axis=1))), 1e-12)
        f_sqrt_arr = mx.sqrt(
            mx.maximum(mx.array(f_diag, dtype=mx.float32), 1e-12)
            / mx.maximum(mx.mean(mx.array(f_diag, dtype=mx.float32)), 1e-12)
        )[:, None]
        x = captures[prefix + "normalized"].astype(mx.float32)
        c = captures[prefix + "context"].astype(mx.float32)

        if "deltanet" in runtime.layers[l]:
            dc = runtime.layers[l]["deltanet"]
            qkv, z, out = (p[prefix + key].astype(mx.float32) for key in ("qkv_weight", "z_weight", "output_decoder_weight"))
            out_f = out * f_sqrt_arr
            hidden = int(qkv.shape[1])
            in_proj_width = int(qkv.shape[0] + z.shape[0])
            out_width = int(out.shape[1])
            exact_in_scalars = in_proj_width * hidden
            exact_out_scalars = hidden * out_width
            c_in = hidden + in_proj_width
            c_out = out_width + hidden
            k_total = int(dc["key_heads"]) * int(dc["key_head_dimension"])
            vh = int(dc["value_heads"])
            q_w, k_w, v_w = qkv[:k_total], qkv[k_total : 2 * k_total], qkv[2 * k_total :]
            norm_w = p.get(prefix + "norm_weight")
            if norm_w is not None:
                gain = norm_w.astype(mx.float32)
                if dc.get("norm", {}).get("scale_parameterization") == "unit_offset":
                    gain = gain + 1.0
                gain_v = mx.tile(mx.maximum(mx.abs(gain), 1e-3), vh)[:, None]
                v_w = v_w * gain_v
                z_eff = z * gain_v
            else:
                z_eff = z
            ve = out_f @ v_w
            ze = out_f @ z_eff
            grams = [w.T @ w for w in (q_w, k_w, ve, ze)]
            metric = sum(scale * g / mx.maximum(mx.sum(mx.diag(g)), 1e-12) for scale, g in zip((1.0, 1.0, 2.0, 1.0), grams))
        else:
            q, k, v, out = (p[prefix + key].astype(mx.float32) for key in ("q_weight", "k_weight", "v_weight", "output_decoder_weight"))
            out_f = out * f_sqrt_arr
            hidden = int(q.shape[1])
            q_width = int(q.shape[0])
            kv_width = int(k.shape[0])
            out_width = int(out.shape[1])
            exact_in_scalars = (q_width + 2 * kv_width) * hidden
            exact_out_scalars = hidden * out_width
            c_in = hidden + q_width + 2 * kv_width
            c_out = out_width + hidden
            config = runtime.layers[l]["attention"]
            head_dim = int(config["head_dimension"])

            def qk_effective(weight, key):
                gain = p.get(prefix + key)
                if gain is None:
                    return weight
                spec = config.get("qk_norm", {})
                gain = gain + 1 if spec.get("scale_parameterization") == "unit_offset" else gain
                scale = mx.maximum(mx.abs(gain), 1e-3)
                if key == "q_norm_weight" and config.get("output_gate", False):
                    scale = mx.concatenate((scale, mx.ones_like(scale)), axis=0)
                return weight * mx.tile(scale, weight.shape[0] // scale.shape[0])[:, None]

            qe, ke = qk_effective(q, "q_norm_weight"), qk_effective(k, "k_norm_weight")
            repeats = int(config["query_heads"]) // int(config["key_value_heads"])
            repeated_v = mx.repeat(v.reshape((-1, head_dim, v.shape[1])), repeats, axis=0).reshape((out.shape[1], v.shape[1]))
            ve = out_f @ repeated_v
            grams = [w.T @ w for w in (qe, ke, ve)]
            metric = sum(scale * g / mx.maximum(mx.sum(mx.diag(g)), 1e-12) for scale, g in zip((1.0, 1.0, 2.0), grams))

        cov_x = (x.T @ x) / x.shape[0]
        cov_x_reg = cov_x + 0.15 * mx.maximum(mx.sum(mx.diag(cov_x)) / hidden, 1e-12) * mx.eye(hidden)
        pb_in = cov_x_reg @ metric @ cov_x_reg
        ev_x = mx.linalg.eigvalsh((pb_in + pb_in.T) * 0.5, stream=mx.cpu)
        cov_c = (c.T @ c) / c.shape[0]
        cov_c_reg = cov_c + 0.15 * mx.maximum(mx.sum(mx.diag(cov_c)) / out_width, 1e-12) * mx.eye(out_width)
        out_gram = out_f @ cov_c_reg @ out_f.T
        ev_o = mx.linalg.eigvalsh((out_gram + out_gram.T) * 0.5, stream=mx.cpu)
        mx.eval(ev_x, ev_o)
        ex_np = np.maximum(np.asarray(ev_x, dtype=np.float64)[::-1], 0.0)
        eo_np = np.maximum(np.asarray(ev_o, dtype=np.float64)[::-1], 0.0)
        ex_np /= max(ex_np.sum(), 1e-12)
        eo_np /= max(eo_np.sum(), 1e-12)

        in_tail = np.zeros(hidden + 1, dtype=np.float64)
        out_tail = np.zeros(min(hidden, out_width) + 1, dtype=np.float64)
        in_tail[:hidden] = 1.0 - np.concatenate([[0.0], np.cumsum(ex_np[:-1])])
        out_tail[: min(hidden, out_width)] = 1.0 - np.concatenate([[0.0], np.cumsum(eo_np[: min(hidden, out_width) - 1])])

        max_factored_in = max((exact_in_scalars - 1) // c_in, min_rank)
        max_factored_out = max((exact_out_scalars - 1) // c_out, min_rank)
        in_candidates = [r for r in range(min_rank, min(max_factored_in, hidden) + 1, rank_step)] + [hidden]
        out_candidates = [r for r in range(min_rank, min(max_factored_out, min(hidden, out_width)) + 1, rank_step)] + [min(hidden, out_width)]

        layer_specs[l] = {
            "omega": omega,
            "hidden": hidden,
            "out_full": min(hidden, out_width),
            "exact_in_scalars": exact_in_scalars,
            "exact_out_scalars": exact_out_scalars,
            "c_in": c_in,
            "c_out": c_out,
            "in_tail": in_tail,
            "out_tail": out_tail,
            "in_candidates": in_candidates,
            "out_candidates": out_candidates,
        }

    def evaluate_mu(mu: float):
        allocations = {}
        total_removed = 0
        total_distortion = 0.0
        for l in indices:
            s = layer_specs[l]
            omega = s["omega"]
            best_in = min(
                s["in_candidates"],
                key=lambda r: omega * s["in_tail"][r] - mu * (0 if r == s["hidden"] else s["exact_in_scalars"] - s["c_in"] * r),
            )
            best_out = min(
                s["out_candidates"],
                key=lambda r: omega * s["out_tail"][r] - mu * (0 if r == s["out_full"] else s["exact_out_scalars"] - s["c_out"] * r),
            )
            rem_in = 0 if best_in == s["hidden"] else s["exact_in_scalars"] - s["c_in"] * best_in
            rem_out = 0 if best_out == s["out_full"] else s["exact_out_scalars"] - s["c_out"] * best_out
            dist = omega * (s["in_tail"][best_in] + s["out_tail"][best_out])
            allocations[l] = {
                "input_rank": best_in,
                "output_rank": best_out,
                "input_exact": best_in == s["hidden"],
                "output_exact": best_out == s["out_full"],
                "omega": omega,
                "scalars_removed": int(rem_in + rem_out),
                "fisher_distortion": float(dist),
            }
            total_removed += int(rem_in + rem_out)
            total_distortion += float(dist)
        return total_removed, total_distortion, allocations

    max_rem, _, _ = evaluate_mu(1e9)
    if target_scalars_removed > max_rem:
        raise ValueError(f"target_scalars_removed ({target_scalars_removed}) exceeds maximum achievable ({max_rem})")
    lo, hi = 0.0, 1.0
    while evaluate_mu(hi)[0] < target_scalars_removed:
        hi *= 2.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if evaluate_mu(mid)[0] < target_scalars_removed:
            lo = mid
        else:
            hi = mid
    removed, distortion, allocations = evaluate_mu(hi)
    return {
        "kind": "kkt_pullback_fisher_waterfill_schedule",
        "target_scalars_removed": target_scalars_removed,
        "achieved_scalars_removed": removed,
        "total_fisher_distortion": distortion,
        "lagrange_multiplier_mu": hi,
        "layers": allocations,
    }


def allocate_waterfill_joint_ranks(
    runtime: Any,
    batches: Sequence[Mapping[str, Any]],
    *,
    target_scalars_removed: int,
    chart_count: int = 4,
    chart_rank: int = 16,
    generator_rank: int | None = None,
    mlp_expected_relative_error: float = 0.50,
    min_mlp_layer_spacing: int = 2,
    rank_step: int = 1,
    min_rank: int = 384,
    fisher_max_tokens: int = 32,
    fisher_estimator: str = "hutchinson",
    fisher_probes: int = 8,
) -> dict[str, Any]:
    """Joint KKT Pullback-Fisher water-filling across all attention and MLP blocks.

    Ranks MLP layers by Omega_{l,mlp} = E[y_l^T F_{mlp,l} y_l] and selects the
    lowest-distortion non-adjacent MLP blocks whose marginal Fisher distortion
    per scalar removed falls below the water-filling threshold, allocating the
    remaining scalar budget across attention blocks via
    ``allocate_waterfill_attention_ranks``.
    """
    mx = _mx()
    _rank(target_scalars_removed, 2**31 - 1, "target_scalars_removed")
    _rank(chart_count, 1024, "chart_count")
    _rank(chart_rank, 2048, "chart_rank")
    generator_rank = chart_rank + 1 if generator_rank is None else generator_rank
    _rank(generator_rank, chart_rank + 1, "generator_rank")
    err_rel = _positive(mlp_expected_relative_error, "mlp_expected_relative_error")
    layer_count = len(runtime.layers)
    mlp_sites = [f"mlp.{l}.output" for l in range(layer_count)]
    captures = capture_runtime_rows(runtime, batches, mlp_sites)
    fisher_diag = _resolve_fisher_diagonal(
        runtime, batches, mlp_sites,
        fisher_estimator=fisher_estimator, fisher_max_tokens=fisher_max_tokens, fisher_probes=fisher_probes,
    )

    mlp_candidates = []
    for l in range(layer_count):
        prefix = f"mlp.{l}."
        p = runtime.parameters
        if any(prefix + k not in p for k in ("gate_weight", "up_weight", "down_weight")):
            continue
        gw = p[prefix + "gate_weight"]
        inter, hidden = int(gw.shape[0]), int(gw.shape[1])
        exact_scalars = 3 * inter * hidden
        chart_scalars = (
            hidden * hidden
            + hidden
            + chart_count * hidden
            + chart_count * hidden * chart_rank
            + chart_count
            + chart_count * (chart_rank + 1) * generator_rank
            + chart_count * generator_rank * hidden
        )
        rem_mlp = exact_scalars - chart_scalars
        if rem_mlp <= 0:
            continue
        y = np.asarray(captures[prefix + "output"].astype(mx.float32), dtype=np.float64)
        f_diag = np.asarray(fisher_diag[prefix + "output"].astype(mx.float32), dtype=np.float64)
        omega_mlp = max(float(np.mean(np.sum((y * y) * f_diag[None, :], axis=1))), 1e-12)
        dist_mlp = omega_mlp * (err_rel ** 2)
        mlp_candidates.append({
            "layer": l,
            "omega_mlp": omega_mlp,
            "scalars_removed": int(rem_mlp),
            "fisher_distortion": float(dist_mlp),
            "distortion_per_scalar": float(dist_mlp / rem_mlp),
        })

    mlp_candidates.sort(key=lambda item: item["distortion_per_scalar"])

    def _select(remaining_budget: int) -> list[dict[str, Any]]:
        selected: list[dict[str, Any]] = []
        used = 0
        for item in mlp_candidates:
            if any(abs(item["layer"] - s["layer"]) < min_mlp_layer_spacing for s in selected):
                continue
            if used + item["scalars_removed"] <= remaining_budget:
                selected.append(item)
                used += item["scalars_removed"]
        return selected

    # KKT marginal-consistency pass: a chart-MLP swap is only optimal if its
    # distortion-per-scalar is below the attention water-filling threshold mu
    # set by the budget it frees. Drop the worst selected MLP while its
    # distortion-per-scalar exceeds that mu, then backfill cheaper ones.
    selected_mlps = _select(target_scalars_removed)
    for _ in range(8):
        removed = sum(s["scalars_removed"] for s in selected_mlps)
        attn_probe = allocate_waterfill_attention_ranks(
            runtime,
            batches,
            target_scalars_removed=max(target_scalars_removed - removed, 0),
            rank_step=rank_step,
            min_rank=min_rank,
            fisher_max_tokens=fisher_max_tokens,
            fisher_estimator=fisher_estimator,
            fisher_probes=fisher_probes,
        )
        mu = attn_probe["lagrange_multiplier_mu"]
        worst = max(selected_mlps, key=lambda s: s["distortion_per_scalar"], default=None)
        if worst is None or worst["distortion_per_scalar"] <= mu:
            break
        selected_mlps = [s for s in selected_mlps if s is not worst]
        budget_left = target_scalars_removed - sum(s["scalars_removed"] for s in selected_mlps)
        for item in mlp_candidates:
            if item in selected_mlps or item["distortion_per_scalar"] > mu:
                continue
            if any(abs(item["layer"] - s["layer"]) < min_mlp_layer_spacing for s in selected_mlps):
                continue
            if item["scalars_removed"] <= budget_left:
                selected_mlps.append(item)
                budget_left -= item["scalars_removed"]

    mlp_removed = sum(s["scalars_removed"] for s in selected_mlps)
    remaining = max(target_scalars_removed - mlp_removed, 0)
    if remaining > 0:
        attn_schedule = allocate_waterfill_attention_ranks(
            runtime,
            batches,
            target_scalars_removed=remaining,
            rank_step=rank_step,
            min_rank=min_rank,
            fisher_max_tokens=fisher_max_tokens,
            fisher_estimator=fisher_estimator,
            fisher_probes=fisher_probes,
        )
    else:
        attn_schedule = {
            "achieved_scalars_removed": 0,
            "total_fisher_distortion": 0.0,
            "layers": {},
        }

    return {
        "kind": "kkt_pullback_fisher_joint_waterfill_schedule",
        "target_scalars_removed": target_scalars_removed,
        "achieved_scalars_removed": int(mlp_removed + attn_schedule["achieved_scalars_removed"]),
        "mlp_scalars_removed": int(mlp_removed),
        "attention_scalars_removed": int(attn_schedule["achieved_scalars_removed"]),
        "selected_mlp_layers": sorted(item["layer"] for item in selected_mlps),
        "mlp_candidates_ranked": mlp_candidates,
        "attention_schedule": attn_schedule,
    }


def allocate_waterfill_deltanet_carrier_ranks(
    runtime: Any,
    batches: Sequence[Mapping[str, Any]],
    *,
    target_state_scalars_removed: int | None = None,
    target_compression_ratio: float | None = None,
    layer_indices: Sequence[int] | None = None,
    rank_step: int = 32,
    min_rank: int = 32,
    fisher_max_tokens: int = 16,
    fisher_estimator: str = "hutchinson",
    fisher_probes: int = 8,
    captures: Mapping[str, Any] | None = None,
    fisher_diagonal: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Allocate per-layer GatedDeltaNet carrier ranks r_l via KKT Fisher water-filling (Play 2).

    Solves the Lagrangian rate-distortion allocation across all selected DeltaNet
    recurrent carriers S_l in R^{B x Hv x Dv x r_l}:
        min_{r_l} sum_l Omega_l D_l(r_l) - mu * sum_l Hv * Dv * (Dk - r_l)
    where Omega_l = E[y_l^T F_{deltanet.l.output} y_l] is layer l's Pullback-Fisher
    vitality and D_l(r_l) is the normalized spectral tail of the Fisher-pullback
    carrier Gram ``Cov(q) D_q Cov(q) + Cov(k) D_k Cov(k)`` truncated at rank r_l.
    Default ``rank_step=32, min_rank=32`` keeps every candidate rank aligned to the
    32-element SIMD Metal kernel boundary.
    """
    mx = _mx()
    _rank(rank_step, 2048, "rank_step")
    _rank(min_rank, 2048, "min_rank")
    indices = tuple(
        (i for i, layer in enumerate(runtime.layers) if "deltanet" in layer)
        if layer_indices is None else layer_indices
    )
    if not indices or len(set(indices)) != len(indices):
        raise ValueError("layer_indices must name unique existing deltanet layers")
    for l in indices:
        if not 0 <= l < len(runtime.layers) or "deltanet" not in runtime.layers[l]:
            raise ValueError(f"layer {l} is not a deltanet layer")
        if f"deltanet.{l}.carrier_basis" in runtime.parameters:
            raise ValueError("carrier water-filling requires unreduced source deltanet carriers")

    out_sites = [f"deltanet.{l}.output" for l in indices]
    qk_sites = [s for l in indices for s in (f"deltanet.{l}.q", f"deltanet.{l}.k")]
    needed_sites = out_sites + qk_sites
    if captures is None or any(s not in captures for s in needed_sites):
        captures = capture_runtime_rows(runtime, batches, needed_sites)
    if fisher_diagonal is None or any(s not in fisher_diagonal for s in needed_sites):
        fisher_diagonal = _resolve_fisher_diagonal(
            runtime, batches, needed_sites,
            fisher_estimator=fisher_estimator, fisher_max_tokens=fisher_max_tokens, fisher_probes=fisher_probes,
        )

    total_exact_scalars = 0
    layer_specs = {}
    for l in indices:
        prefix = f"deltanet.{l}."
        dc = runtime.layers[l]["deltanet"]
        kh = int(dc["key_heads"])
        vh = int(dc["value_heads"])
        kd = int(dc["key_head_dimension"])
        vd = int(dc["value_head_dimension"])
        exact_scalars = vh * vd * kd
        total_exact_scalars += exact_scalars

        y = np.asarray(captures[prefix + "output"].astype(mx.float32), dtype=np.float64)
        f_out = np.asarray(fisher_diagonal[prefix + "output"].astype(mx.float32), dtype=np.float64)
        omega = max(float(np.mean(np.sum((y * y) * f_out[None, :], axis=1))), 1e-12)

        q_unit = captures[prefix + "q"].astype(mx.float32).reshape((-1, kh, kd)) * math.sqrt(float(kd))
        k = captures[prefix + "k"].astype(mx.float32).reshape((-1, kh, kd))
        fq_unit = mx.maximum(
            mx.array(fisher_diagonal[prefix + "q"], dtype=mx.float32).reshape((kh, kd)) / float(kd),
            1e-12,
        )
        fk = mx.maximum(mx.array(fisher_diagonal[prefix + "k"], dtype=mx.float32).reshape((kh, kd)), 1e-12)
        n_rows = float(q_unit.shape[0])

        head_evs = []
        for h in range(kh):
            qh, kh_rows = q_unit[:, h, :], k[:, h, :]
            cov_q = (qh.T @ qh) / n_rows
            cov_k = (kh_rows.T @ kh_rows) / n_rows
            joint_mean = mx.maximum(0.5 * (mx.mean(fq_unit[h]) + mx.mean(fk[h])), 1e-12)
            wq = fq_unit[h] / joint_mean
            wk = fk[h] / joint_mean
            cq_w = cov_q * mx.sqrt(wq)[None, :]
            ck_w = cov_k * mx.sqrt(wk)[None, :]
            sum_w = cq_w + ck_w
            gram = 0.5 * (sum_w @ sum_w.T + cq_w @ cq_w.T + ck_w @ ck_w.T)
            ev = mx.linalg.eigvalsh((gram + gram.T) * 0.5, stream=mx.cpu)
            head_evs.append(ev)
        mx.eval(head_evs)
        ev_sum = sum(np.maximum(np.asarray(ev, dtype=np.float64)[::-1], 0.0) for ev in head_evs)
        ev_sum /= max(float(ev_sum.sum()), 1e-12)
        tail = np.zeros(kd + 1, dtype=np.float64)
        tail[:kd] = 1.0 - np.concatenate([[0.0], np.cumsum(ev_sum[:-1])])

        candidates = sorted({*(r for r in range(min_rank, kd + 1, rank_step) if r <= kd), kd})
        layer_specs[l] = {
            "omega": omega,
            "kd": kd,
            "scalars_per_rank": vh * vd,
            "exact_scalars": exact_scalars,
            "tail": tail,
            "candidates": candidates,
        }

    if target_state_scalars_removed is None:
        if target_compression_ratio is None:
            raise ValueError("Specify target_state_scalars_removed or target_compression_ratio")
        ratio = float(target_compression_ratio)
        if not 0.0 < ratio < 1.0:
            raise ValueError("target_compression_ratio must lie in (0, 1)")
        target_state_scalars_removed = int(round(total_exact_scalars * (1.0 - ratio)))
    else:
        _rank(target_state_scalars_removed, 2**31 - 1, "target_state_scalars_removed")

    def evaluate_mu(mu: float):
        allocations = {}
        total_removed = 0
        total_distortion = 0.0
        for l in indices:
            s = layer_specs[l]
            omega = s["omega"]
            kd = s["kd"]
            spr = s["scalars_per_rank"]
            best_r = min(
                s["candidates"],
                key=lambda r: omega * s["tail"][r] - mu * (spr * (kd - r)),
            )
            rem = spr * (kd - best_r)
            dist = omega * s["tail"][best_r]
            allocations[l] = {
                "carrier_rank": int(best_r),
                "full_carrier_dimension": int(kd),
                "carrier_exact": best_r == kd,
                "omega": float(omega),
                "tail_fraction": float(s["tail"][best_r]),
                "state_scalars_kept": int(spr * best_r),
                "state_scalars_removed": int(rem),
                "fisher_distortion": float(dist),
            }
            total_removed += int(rem)
            total_distortion += float(dist)
        return total_removed, total_distortion, allocations

    max_rem, _, _ = evaluate_mu(1e9)
    if target_state_scalars_removed > max_rem:
        raise ValueError(
            f"target_state_scalars_removed ({target_state_scalars_removed}) exceeds maximum achievable ({max_rem})"
        )
    lo, hi = 0.0, 1e-6
    while evaluate_mu(hi)[0] < target_state_scalars_removed:
        hi *= 2.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if evaluate_mu(mid)[0] < target_state_scalars_removed:
            lo = mid
        else:
            hi = mid
    removed, distortion, allocations = evaluate_mu(hi)
    kept = total_exact_scalars - removed
    return {
        "kind": "kkt_pullback_fisher_deltanet_carrier_waterfill_schedule",
        "total_exact_state_scalars": int(total_exact_scalars),
        "target_state_scalars_removed": int(target_state_scalars_removed),
        "achieved_state_scalars_removed": int(removed),
        "achieved_state_scalars_kept": int(kept),
        "achieved_compression_ratio": float(kept / max(total_exact_scalars, 1)),
        "total_fisher_distortion": float(distortion),
        "lagrange_multiplier_mu": float(hi),
        "layers": allocations,
    }


def fit_chart_attention(
    runtime: Any,
    layer_index: int,
    captures: Mapping[str, Any],
    *,
    value_rank: int,
    chart_count: int = 4,
    chart_rank: int = 16,
    generator_rank: int | None = None,
    fisher_diagonal: Mapping[str, Any] | None = None,
    row_weights: Any = None,
    relative_ridge: float = 0.01,
    temperature: float = 1.0,
    kmeans_iterations: int = 6,
    solver: str = "mlx",
) -> MLXFitResult:
    """Crush full-attention ``o_proj`` via per-query-head bases + chart generators.

    1. Compresses each of the ``Qh`` query heads' ``Dh``-dimensional attention
       context fiber through ``attention.{i}.value_basis`` (``[Qh, Dh, value_rank]``),
       crushing ``output_decoder_weight`` directly from ``[D, Qh * Dh]`` to
       ``[D, Qh * value_rank]`` with no full-width encoder matrix.
    2. Fits ``chart_count`` deflated residual-pullback charts + generator nodes
       (``chart_centers``, ``chart_bases``, ``chart_distance_scales``,
       ``local_generator_encoders``, ``chart_mode_decoders``) to the residual
       operator left behind by the crushed per-head context fiber.
    """
    mx = _mx()
    backend = _Solver(solver)
    ridge = _positive(relative_ridge, "relative_ridge")
    temperature = _positive(temperature, "temperature")
    _rank(kmeans_iterations, 10_000, "kmeans_iterations")
    if not 0 <= layer_index < len(runtime.layers) or "attention" not in runtime.layers[layer_index]:
        raise ValueError("chart attention fitting requires a full-attention layer index")
    prefix = f"attention.{layer_index}."
    _require_no_incident_transports(runtime, prefix[:-1])
    p = runtime.parameters
    if prefix + "value_basis" in p or prefix + "chart_centers" in p or prefix + "output_encoder_weight" in p:
        raise ValueError("chart attention fitting requires an unreduced attention output")
    quantized = prefix + "output_decoder_weight.scales" in p
    if quantized:
        quant = runtime.config.get("quantization") or {}
        q_gs, q_bits, q_mode = (int(quant.get("group_size", 64)), int(quant.get("bits", 4)),
                                str(quant.get("mode", "affine")))
        deployment_dtype = p[prefix + "output_decoder_weight.scales"].dtype
        w_out = mx.dequantize(p[prefix + "output_decoder_weight"],
                              scales=p[prefix + "output_decoder_weight.scales"],
                              biases=p.get(prefix + "output_decoder_weight.biases"),
                              group_size=q_gs, bits=q_bits, mode=q_mode).astype(mx.float32)
    else:
        deployment_dtype = p[prefix + "output_decoder_weight"].dtype
        w_out = p[prefix + "output_decoder_weight"].astype(mx.float32)

    x = _rows(captures[prefix + "context"], "attention contexts")
    n, d_ctx = x.shape
    d_out = w_out.shape[0]
    ac = runtime.layers[layer_index]["attention"]
    qh, d_head = int(ac["query_heads"]), int(ac["head_dimension"])
    _rank(value_rank, d_head, "value_rank")
    _rank(chart_count, n, "chart_count")
    _rank(chart_rank, d_ctx, "chart_rank")
    generator_rank = chart_rank + 1 if generator_rank is None else generator_rank
    _rank(generator_rank, chart_rank + 1, "generator_rank")
    weights = _weights(row_weights, n)

    f_sqrt, _ = _output_fisher_sqrt(fisher_diagonal, prefix + "output", d_out)
    xh = x.reshape(n, qh, d_head)
    wh_out = w_out.reshape(d_out, qh, d_head)
    head_bases, w_crushed_list = [], []
    for h in range(qh):
        xh_h = xh[:, h, :]
        wh_h = wh_out[:, h, :]
        cov_h = xh_h.T @ (xh_h * weights[:, None])
        cov_h = cov_h + ridge * mx.maximum(mx.sum(mx.diag(cov_h)) / d_head, 1e-12) * mx.eye(d_head)
        wh_m = wh_h * f_sqrt[:, None] if f_sqrt is not None else wh_h
        m_h = wh_m.T @ wh_m
        u_h = _leading_basis(cov_h @ m_h @ cov_h, value_rank, backend)
        rec_h = (
            u_h.T
            if value_rank == d_head
            else anchored_ridge(xh_h @ u_h, xh_h, row_weights=weights, anchor=u_h.T, relative_ridge=ridge, solver=solver)
        )
        head_bases.append(u_h)
        w_crushed_list.append(wh_h @ rec_h.T)
    value_basis = mx.stack(head_bases, axis=0)
    w_crushed = mx.concatenate(w_crushed_list, axis=1)

    updates = {prefix + "value_basis": value_basis.astype(deployment_dtype)}
    if quantized:
        if w_crushed.shape[-1] % q_gs:
            raise ValueError("crushed output_decoder_weight width must be a multiple of quantization group_size")
        wq, sc_q, bi_q = mx.quantize(w_crushed.astype(deployment_dtype), group_size=q_gs, bits=q_bits, mode=q_mode)
        updates[prefix + "output_decoder_weight"] = wq
        updates[prefix + "output_decoder_weight.scales"] = sc_q
        updates[prefix + "output_decoder_weight.biases"] = bi_q
        w_dep = mx.dequantize(wq, scales=sc_q, biases=bi_q, group_size=q_gs, bits=q_bits, mode=q_mode).astype(mx.float32)
    else:
        updates[prefix + "output_decoder_weight"] = w_crushed.astype(deployment_dtype)
        w_dep = updates[prefix + "output_decoder_weight"].astype(mx.float32)

    y_exact = x @ w_out.T
    z_base = mx.einsum("nhd,hdr->nhr", xh, value_basis.astype(mx.float32)).reshape(n, qh * value_rank)
    y_base = z_base @ w_dep.T
    residual = y_exact - y_base

    w_full_approx = mx.concatenate(
        [w_dep[:, h * value_rank : (h + 1) * value_rank] @ value_basis[h].astype(mx.float32).T for h in range(qh)],
        axis=1,
    )
    w_res = w_out - w_full_approx
    w_res_m = w_res * f_sqrt[:, None] if f_sqrt is not None else w_res
    m_rem = w_res_m.T @ w_res_m

    mean = mx.sum(x * weights[:, None], axis=0)
    first = int(mx.argmax(mx.sum((x - mean) ** 2, axis=1) * weights).item())
    centers = [x[first]]
    nearest = mx.sum((x - centers[0]) ** 2, axis=1)
    for _ in range(1, chart_count):
        chosen = int(mx.argmax(nearest * weights).item())
        centers.append(x[chosen])
        nearest = mx.minimum(nearest, mx.sum((x - centers[-1]) ** 2, axis=1))
    centers = mx.stack(centers)
    for _ in range(kmeans_iterations):
        distance = mx.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        assignment = mx.argmin(distance, axis=1)
        centers = mx.stack([
            mx.where(
                mx.sum(weights * (assignment == c)) > 1e-12,
                mx.sum(x * (weights * (assignment == c))[:, None], axis=0) / mx.maximum(mx.sum(weights * (assignment == c)), 1e-12),
                centers[c],
            )
            for c in range(chart_count)
        ])
    displacement = x[:, None, :] - centers[None, :, :]
    distance = mx.sum(displacement ** 2, axis=-1)
    assignment = mx.argmin(distance, axis=1)
    global_cov = x.T @ (x * weights[:, None])
    global_scale = mx.maximum(mx.sum(mx.diag(global_cov)), 1e-8)
    bases, scales, anchors = [], [], []
    for c in range(chart_count):
        wc = weights * (assignment == c)
        mass = mx.sum(wc)
        loc = displacement[:, c, :]
        l_cov = loc.T @ (loc * wc[:, None]) / mx.maximum(mass, 1e-12) + 0.1 * global_cov
        b_c = _leading_basis(l_cov @ m_rem @ l_cov, chart_rank, backend)
        bases.append(b_c)
        sc = mx.sum(distance[:, c] * wc) / mx.maximum(mass, 1e-12)
        scales.append(mx.sqrt(mx.maximum(sc, global_scale * 0.01)))
        proj_perp = mx.eye(d_ctx) - b_c @ b_c.T
        m_rem = proj_perp @ m_rem @ proj_perp
        g0 = (centers[c] @ w_res.T)[None, :]
        g1 = (w_res @ b_c).T
        anchors.append(mx.concatenate([g0, g1], axis=0)[:generator_rank])
    bases, scales = mx.stack(bases), mx.stack(scales)
    anchor_dec = mx.concatenate(anchors, axis=0)
    encoders = mx.broadcast_to(mx.eye(chart_rank + 1)[:, :generator_rank], (chart_count, chart_rank + 1, generator_rank))
    membership = mx.softmax(-0.5 * distance / (scales[None, :] ** 2 * temperature), axis=-1)
    coordinates = mx.einsum("nch,chr->ncr", displacement, bases)
    augmented = mx.concatenate((mx.ones((n, chart_count, 1)), coordinates), axis=-1)
    features = (membership[:, :, None] * mx.einsum("ncr,crg->ncg", augmented, encoders)).reshape((n, -1))
    decoded = anchored_ridge(
        features, residual, row_weights=weights, anchor=anchor_dec, relative_ridge=max(ridge, 0.05), solver=solver
    ).reshape((chart_count, generator_rank, d_out))
    for k_name, val in (
        ("chart_centers", centers),
        ("chart_bases", bases),
        ("chart_distance_scales", scales),
        ("local_generator_encoders", encoders),
        ("chart_mode_decoders", decoded),
    ):
        updates[prefix + k_name] = val.astype(deployment_dtype)
    mx.eval(updates)

    y_chart = y_base + features @ decoded.reshape((-1, d_out))
    err_base = mx.sqrt(mx.sum((y_base - y_exact) ** 2) / mx.maximum(mx.sum(y_exact ** 2), 1e-12))
    err_chart = mx.sqrt(mx.sum((y_chart - y_exact) ** 2) / mx.maximum(mx.sum(y_exact ** 2), 1e-12))
    fitted = runtime.with_parameters(
        updates,
        layer_overrides={layer_index: {"attention": {"value_rank": value_rank, "temperature": temperature}}},
    )
    return MLXFitResult(fitted, updates, {
        "kind": "per_head_value_fiber_and_deflated_chart_generator_attention",
        "solver": solver,
        "capture_rows": n,
        "value_rank": value_rank,
        "chart_count": chart_count,
        "chart_rank": chart_rank,
        "generator_rank": generator_rank,
        "base_relative_error": float(err_base.item()),
        "chart_relative_error": float(err_chart.item()),
        "deployment_dtype": (f"quantized_{q_bits}bit_gs{q_gs}_{q_mode}" if quantized else str(deployment_dtype)),
        "heldout_confirmation": False,
        "mlx_enable_tf32": os.environ.get("MLX_ENABLE_TF32", "backend_default"),
    })


def fit_bottleneck_swiglu(
    runtime: Any,
    layer_index: int,
    captures: Mapping[str, Any],
    *,
    intermediate_rank: int,
    cluster_count: int = 4,
    fisher_diagonal: Mapping[str, Any] | None = None,
    teacher_captures: Mapping[str, Any] | None = None,
    drift_gain: float = 1.0,
    row_weights: Any = None,
    relative_ridge: float = 0.25,
    conditional_selection: bool = True,
    gptq_error_feedback: bool = True,
) -> MLXFitResult:
    """Compress a SwiGLU MLP to ``intermediate_rank`` channels and partition into co-activating neuron clusters.

    1. Scores each intermediate neuron j by priority-ordered Cholesky / Woodbury OBS
       conditional Pullback-Fisher energy (demoting collinear duplicates that W_refit absorbs).
    2. Partitions the ``intermediate_rank`` surviving neurons into ``cluster_count`` balanced,
       contiguous co-activating neuron clusters via spectral SVD on standardized log firing energy.
    3. Slices ``gate_weight`` and ``up_weight`` (including 4-bit ``.scales`` and ``.biases``
       when quantized) bit-exactly in clustered order with zero requantization loss.
    4. Refits ``down_weight`` via auto-switched primal/dual anchored ridge around ``W_0``
       (with optional closed-form residual-stream drift cancellation when ``teacher_captures``
       is supplied), followed by group-wise block-GPTQ error-feedback 4-bit quantization.
    """
    mx = _mx()
    ridge = _positive(relative_ridge, "relative_ridge")
    _rank(cluster_count, 1024, "cluster_count")
    if not 0 <= layer_index < len(runtime.layers):
        raise ValueError("layer_index out of range")
    prefix = f"mlp.{layer_index}."
    p = runtime.parameters
    if any(prefix + k not in p for k in ("gate_weight", "up_weight", "down_weight")):
        raise ValueError("bottleneck SwiGLU fitting requires an unchart-replaced SwiGLU MLP")
    quantized = prefix + "gate_weight.scales" in p
    if quantized:
        quant = runtime.config.get("quantization") or {}
        q_gs, q_bits, q_mode = (int(quant.get("group_size", 64)), int(quant.get("bits", 4)),
                                str(quant.get("mode", "affine")))
        if intermediate_rank % q_gs:
            raise ValueError("intermediate_rank must be a multiple of quantization group_size")
        deployment_dtype = p[prefix + "gate_weight.scales"].dtype

        def dense(key):
            return mx.dequantize(p[key], scales=p[key + ".scales"], biases=p.get(key + ".biases"),
                                 group_size=q_gs, bits=q_bits, mode=q_mode).astype(mx.float32)
    else:
        q_gs = 1
        deployment_dtype = p[prefix + "gate_weight"].dtype

        def dense(key):
            return p[key].astype(mx.float32)

    gw, uw, dw = (dense(prefix + k) for k in ("gate_weight", "up_weight", "down_weight"))
    full_inter = int(gw.shape[0])
    _rank(intermediate_rank, full_inter, "intermediate_rank")
    x = _rows(captures[prefix + "normalized"], "MLP normalized inputs")
    y_raw = _rows(captures[prefix + "output"], "MLP output targets")
    if runtime.layers[layer_index]["mlp"].get("output_norm", {}).get("kind") == "identity":
        y = _compensated_target(
            y_raw, input_site=prefix + "input", target_site=prefix + "output",
            captures=captures, teacher_captures=teacher_captures, drift_gain=drift_gain,
        )
    else:
        y = y_raw
    if x.shape != y.shape:
        raise ValueError("MLP normalized/output capture shapes must match")
    weights = _weights(row_weights, x.shape[0])

    g = x @ gw.T
    u = x @ uw.T
    act = (g * mx.sigmoid(g)) * u
    mx.eval(act, dw)
    act_np = np.asarray(act, dtype=np.float32)
    dw_np = np.asarray(dw, dtype=np.float32)
    w_np = np.asarray(weights, dtype=np.float32)
    sqrt_w = np.sqrt(w_np.astype(np.float64))[:, None]
    if fisher_diagonal is not None and prefix + "output" in fisher_diagonal:
        f_np = np.maximum(np.asarray(mx.array(fisher_diagonal[prefix + "output"], dtype=mx.float32)), 1e-12)
        f_np = f_np / max(float(np.mean(f_np)), 1e-12)
    else:
        f_np = np.ones((dw_np.shape[0],), dtype=np.float32)

    col_fisher = np.sum(f_np[:, None] * (dw_np ** 2), axis=0).astype(np.float64)
    if conditional_selection and intermediate_rank < full_inter:
        importance = _conditional_swiglu_importance(act_np.astype(np.float64) * sqrt_w, col_fisher, ridge)
    else:
        act_sq = np.sum((act_np.astype(np.float64) ** 2) * w_np.astype(np.float64)[:, None], axis=0)
        importance = act_sq * col_fisher
    top_sorted = np.sort(np.argsort(-importance)[:intermediate_rank])
    retained_fraction = float(np.sum(importance[top_sorted]) / max(float(np.sum(importance)), 1e-12))

    eff_clusters = (
        cluster_count
        if (cluster_count > 1 and intermediate_rank % (cluster_count * q_gs) == 0 and x.shape[0] >= cluster_count)
        else 1
    )
    if eff_clusters > 1:
        clus_size = intermediate_rank // eff_clusters
        e_kept = (act_np[:, top_sorted] ** 2) * col_fisher[None, top_sorted]
        e_log = np.log1p(e_kept.astype(np.float64))
        e_std = (e_log - np.mean(e_log, axis=0, keepdims=True)) / (np.std(e_log, axis=0, keepdims=True) + 1e-6)
        _, s_v, vt = np.linalg.svd(e_std, full_matrices=False)
        scores = vt[:eff_clusters, :].T * s_v[:eff_clusters]
        clusters = [[] for _ in range(eff_clusters)]
        pref = np.argsort(-scores, axis=1)
        margin = np.max(scores, axis=1) - np.partition(scores, -2, axis=1)[:, -2]
        for ni in np.argsort(-margin):
            for c in pref[ni]:
                if len(clusters[c]) < clus_size:
                    clusters[c].append(top_sorted[ni])
                    break
        selected_order = np.concatenate([np.sort(np.array(c, dtype=np.int32)) for c in clusters])
    else:
        selected_order = top_sorted
    top_mx = mx.array(selected_order, dtype=mx.int32)

    updates = {}
    for wname in ("gate_weight", "up_weight"):
        updates[prefix + wname] = p[prefix + wname][top_mx]
        if quantized:
            updates[prefix + wname + ".scales"] = p[prefix + wname + ".scales"][top_mx]
            if prefix + wname + ".biases" in p:
                updates[prefix + wname + ".biases"] = p[prefix + wname + ".biases"][top_mx]

    dw_kept = dw_np[:, selected_order]
    A = act_np[:, selected_order].astype(np.float64) * sqrt_w
    if intermediate_rank == full_inter and teacher_captures is None:
        W_refit = dw_kept
    else:
        Y = np.asarray(y, dtype=np.float64) * sqrt_w
        W0 = dw_kept.T.astype(np.float64)
        R = Y - A @ W0
        lam = ridge * max(float(np.sum(A * A)) / max(A.shape[1], 1), 1e-12)
        if A.shape[0] <= A.shape[1]:
            g_dual = A @ A.T
            alpha = np.linalg.solve(g_dual + lam * np.eye(A.shape[0], dtype=np.float64), R)
            W_refit = (W0 + A.T @ alpha).T.astype(np.float32)
        else:
            g_primal = A.T @ A
            delta_w = np.linalg.solve(g_primal + lam * np.eye(A.shape[1], dtype=np.float64), A.T @ R)
            W_refit = (W0 + delta_w).T.astype(np.float32)

    if eff_clusters > 1:
        act_ord = act_np[:, selected_order].reshape(act_np.shape[0], eff_clusters, -1)
        clus_energy = np.sum(np.sum(act_ord ** 2, axis=-1) * w_np[:, None], axis=0)
        updates[prefix + "cluster_scales"] = mx.array(
            np.maximum(clus_energy, 1e-8).astype(np.float32), dtype=deployment_dtype
        )

    if quantized:
        if gptq_error_feedback:
            wq, sq, bq, w_dep = _quantize_down_weight_gptq(
                W_refit, A, q_gs=q_gs, q_bits=q_bits, q_mode=q_mode, deployment_dtype=deployment_dtype
            )
        else:
            wq, sq, bq = mx.quantize(mx.array(W_refit, dtype=deployment_dtype),
                                     group_size=q_gs, bits=q_bits, mode=q_mode)
            w_dep = mx.dequantize(wq, scales=sq, biases=bq, group_size=q_gs, bits=q_bits, mode=q_mode).astype(mx.float32)
        updates[prefix + "down_weight"] = wq
        updates[prefix + "down_weight.scales"] = sq
        updates[prefix + "down_weight.biases"] = bq
    else:
        updates[prefix + "down_weight"] = mx.array(W_refit, dtype=deployment_dtype)
        w_dep = updates[prefix + "down_weight"].astype(mx.float32)
    mx.eval(updates)

    y_pred = mx.array(act_np[:, selected_order]) @ w_dep.T
    err = mx.sqrt(mx.sum((y_pred - y) ** 2) / mx.maximum(mx.sum(y ** 2), 1e-12))
    fitted = runtime.with_parameters(
        updates,
        layer_overrides={
            layer_index: {
                "mlp": {
                    "intermediate_size": int(intermediate_rank),
                    "cluster_count": int(eff_clusters),
                }
            }
        },
    )
    return MLXFitResult(fitted, updates, {
        "kind": "fisher_weighted_bottleneck_swiglu",
        "capture_rows": int(x.shape[0]),
        "full_intermediate_size": full_inter,
        "intermediate_rank": int(intermediate_rank),
        "cluster_count": int(eff_clusters),
        "compression_ratio": float(intermediate_rank / full_inter),
        "retained_fisher_importance_fraction": retained_fraction,
        "relative_error": float(err.item()),
        "fisher_weighted": bool(fisher_diagonal is not None and prefix + "output" in fisher_diagonal),
        "deployment_dtype": (f"quantized_{q_bits}bit_gs{q_gs}_{q_mode}" if quantized else str(deployment_dtype)),
        "heldout_confirmation": False,
        "mlx_enable_tf32": os.environ.get("MLX_ENABLE_TF32", "backend_default"),
    })


def allocate_waterfill_mlp_intermediates(
    runtime: Any,
    batches: Sequence[Mapping[str, Any]],
    *,
    target_compression_ratio: float = 0.85,
    layer_indices: Sequence[int] | None = None,
    rank_step: int = 1024,
    min_rank: int = 6144,
    fisher_max_tokens: int = 8,
    fisher_estimator: str = "hutchinson",
    fisher_probes: int = 8,
    captures: Mapping[str, Any] | None = None,
    fisher_diagonal: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Allocate per-layer SwiGLU intermediate widths k_l via KKT Pullback-Fisher water-filling.

    Solves the Lagrangian rate-distortion allocation across all selected SwiGLU MLPs:
        min_{k_l} sum_l Omega_{mlp,l} D_{mlp,l}(k_l) - mu * sum_l 3 * H * (M_l - k_l)
    where Omega_{mlp,l} = E[y_l^T F_{mlp.l.output} y_l] is layer l's Pullback-Fisher
    vitality and D_{mlp,l}(k_l) is the normalized tail of the sorted Pullback-Fisher
    neuron importances truncated at k_l.
    """
    mx = _mx()
    _rank(rank_step, 16384, "rank_step")
    _rank(min_rank, 16384, "min_rank")
    ratio = float(target_compression_ratio)
    if not 0.0 < ratio < 1.0:
        raise ValueError("target_compression_ratio must lie in (0, 1)")
    indices = tuple(
        (i for i in range(len(runtime.layers)) if f"mlp.{i}.gate_weight" in runtime.parameters)
        if layer_indices is None else layer_indices
    )
    if not indices or len(set(indices)) != len(indices):
        raise ValueError("layer_indices must name unique existing MLP layers")
    norm_sites = [f"mlp.{l}.normalized" for l in indices]
    out_sites = [f"mlp.{l}.output" for l in indices]
    needed = norm_sites + out_sites
    if captures is None or any(s not in captures for s in needed):
        captures = capture_runtime_rows(runtime, batches, needed)
    if fisher_diagonal is None or any(s not in fisher_diagonal for s in out_sites):
        fisher_diagonal = _resolve_fisher_diagonal(
            runtime, batches, out_sites,
            fisher_estimator=fisher_estimator, fisher_max_tokens=fisher_max_tokens, fisher_probes=fisher_probes,
        )

    p = runtime.parameters
    quant = runtime.config.get("quantization") or {}
    q_gs, q_bits, q_mode = (int(quant.get("group_size", 64)), int(quant.get("bits", 4)),
                            str(quant.get("mode", "affine")))

    def dense(key):
        if key + ".scales" in p:
            return mx.dequantize(p[key], scales=p[key + ".scales"], biases=p.get(key + ".biases"),
                                 group_size=q_gs, bits=q_bits, mode=q_mode).astype(mx.float32)
        return p[key].astype(mx.float32)

    total_exact_scalars = 0
    layer_specs = {}
    for l in indices:
        prefix = f"mlp.{l}."
        gw, uw, dw = (dense(prefix + k) for k in ("gate_weight", "up_weight", "down_weight"))
        m_full, hidden = int(gw.shape[0]), int(gw.shape[1])
        exact_scalars = 3 * m_full * hidden
        total_exact_scalars += exact_scalars

        x = captures[prefix + "normalized"].astype(mx.float32)
        y = np.asarray(captures[prefix + "output"].astype(mx.float32), dtype=np.float64)
        f_out = np.maximum(np.asarray(fisher_diagonal[prefix + "output"].astype(mx.float32), dtype=np.float64), 1e-12)
        omega = max(float(np.mean(np.sum((y * y) * f_out[None, :], axis=1))), 1e-12)

        g = x @ gw.T
        u = x @ uw.T
        act = (g * mx.sigmoid(g)) * u
        mx.eval(act, dw)
        act_np = np.asarray(act, dtype=np.float64)
        dw_np = np.asarray(dw, dtype=np.float64)
        f_norm = f_out / max(float(np.mean(f_out)), 1e-12)
        col_f = np.sum(f_norm[:, None] * (dw_np ** 2), axis=0)
        imp = _conditional_swiglu_importance(act_np / math.sqrt(max(act_np.shape[0], 1)), col_f, 0.25)
        imp_sorted = np.sort(imp)[::-1]
        imp_sorted /= max(float(imp_sorted.sum()), 1e-12)
        tail = np.zeros(m_full + 1, dtype=np.float64)
        tail[:m_full] = 1.0 - np.concatenate([[0.0], np.cumsum(imp_sorted[:-1])])
        candidates = sorted({*(k for k in range(min_rank, m_full + 1, rank_step) if k <= m_full), m_full})
        layer_specs[l] = {
            "omega": omega,
            "m_full": m_full,
            "scalars_per_neuron": 3 * hidden,
            "exact_scalars": exact_scalars,
            "tail": tail,
            "candidates": candidates,
        }
        mx.clear_cache()

    target_removed = int(round(total_exact_scalars * (1.0 - ratio)))

    def evaluate_mu(mu: float):
        allocations = {}
        total_rem = 0
        total_dist = 0.0
        for l in indices:
            s = layer_specs[l]
            omega, m_full, spn = s["omega"], s["m_full"], s["scalars_per_neuron"]
            best_k = min(
                s["candidates"],
                key=lambda k: omega * s["tail"][k] - mu * (spn * (m_full - k)),
            )
            rem = spn * (m_full - best_k)
            dist = omega * s["tail"][best_k]
            allocations[l] = {
                "intermediate_rank": int(best_k),
                "full_intermediate_size": int(m_full),
                "mlp_exact": best_k == m_full,
                "omega": float(omega),
                "tail_fraction": float(s["tail"][best_k]),
                "scalars_removed": int(rem),
                "fisher_distortion": float(dist),
            }
            total_rem += int(rem)
            total_dist += float(dist)
        return total_rem, total_dist, allocations

    max_rem, _, _ = evaluate_mu(1e9)
    if target_removed > max_rem:
        raise ValueError(f"target_removed ({target_removed}) exceeds max achievable ({max_rem})")
    lo, hi = 0.0, 1e-9
    while evaluate_mu(hi)[0] < target_removed:
        hi *= 2.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if evaluate_mu(mid)[0] < target_removed:
            lo = mid
        else:
            hi = mid
    removed, distortion, allocations = evaluate_mu(hi)
    return {
        "kind": "kkt_pullback_fisher_mlp_intermediate_waterfill_schedule",
        "total_exact_scalars": int(total_exact_scalars),
        "target_scalars_removed": int(target_removed),
        "achieved_scalars_removed": int(removed),
        "achieved_compression_ratio": float((total_exact_scalars - removed) / max(total_exact_scalars, 1)),
        "total_fisher_distortion": float(distortion),
        "lagrange_multiplier_mu": float(hi),
        "layers": allocations,
    }


def _balanced_spectral_partition(energy_matrix: np.ndarray, cluster_count: int) -> list[np.ndarray]:
    """Partition columns of [N_tokens, M_units] energy_matrix into balanced co-activating clusters."""
    m_units = int(energy_matrix.shape[1])
    clus_size = m_units // cluster_count
    e_log = np.log1p(np.maximum(energy_matrix.astype(np.float64), 0.0))
    e_std = (e_log - np.mean(e_log, axis=0, keepdims=True)) / (np.std(e_log, axis=0, keepdims=True) + 1e-6)
    _, s_v, vt = np.linalg.svd(e_std, full_matrices=False)
    k_modes = min(cluster_count, vt.shape[0])
    scores = np.zeros((m_units, cluster_count), dtype=np.float64)
    scores[:, :k_modes] = vt[:k_modes, :].T * s_v[:k_modes]
    clusters: list[list[int]] = [[] for _ in range(cluster_count)]
    pref = np.argsort(-scores, axis=1)
    margin = (
        np.max(scores, axis=1) - np.partition(scores, -2, axis=1)[:, -2]
        if cluster_count > 1 else np.zeros(m_units)
    )
    for ui in np.argsort(-margin):
        for c in pref[ui]:
            if len(clusters[c]) < clus_size:
                clusters[c].append(int(ui))
                break
    return [np.sort(np.array(c, dtype=np.int32)) for c in clusters]


def fit_all_clusters(
    runtime: Any,
    batches: Sequence[Mapping[str, Any]],
    *,
    cluster_count: int = 4,
    captures: Mapping[str, Any] | None = None,
) -> MLXFitResult:
    """Partition all DeltaNet value heads, Attention query heads, and full-width SwiGLU MLPs
    into ``cluster_count`` balanced co-activating clusters without modifying weight values.

    - For each ``deltanet.{l}`` (``Hv`` value heads) and ``attention.{l}`` (``Qh`` query heads),
      groups heads by standardized log context-energy SVD into ``cluster_count`` head clusters,
      storing ``head_cluster_assign`` (``[H]`` int32) and ``head_cluster_scales`` (``[C]``).
    - For each ``mlp.{l}`` that does not yet have ``cluster_scales``, groups its intermediate
      SwiGLU neurons by standardized log firing energy into ``cluster_count`` neuron clusters,
      storing ``cluster_indices`` (``[M]`` int32) and ``cluster_scales`` (``[C]``) without
      requantizing ``gate_weight``, ``up_weight``, or ``down_weight``.
    """
    mx = _mx()
    _rank(cluster_count, 64, "cluster_count")
    p = runtime.parameters
    layer_count = len(runtime.layers)

    ctx_sites = []
    mlp_norm_sites = []
    for i, layer in enumerate(runtime.layers):
        if "deltanet" in layer and f"deltanet.{i}.qkv_weight" in p:
            ctx_sites.append(f"deltanet.{i}.context")
        elif "attention" in layer:
            ctx_sites.append(f"attention.{i}.context")
        if f"mlp.{i}.gate_weight" in p and f"mlp.{i}.cluster_scales" not in p:
            mlp_norm_sites.append(f"mlp.{i}.normalized")

    needed = ctx_sites + mlp_norm_sites
    if captures is None or any(s not in captures for s in needed):
        captures = capture_runtime_rows(runtime, batches, needed)

    quant = runtime.config.get("quantization") or {}
    q_gs, q_bits, q_mode = (int(quant.get("group_size", 64)), int(quant.get("bits", 4)),
                            str(quant.get("mode", "affine")))
    scale_dtype = next(
        (v.dtype for k, v in p.items() if k.endswith(".scales") or k == "terminal.weight"),
        mx.float32,
    )

    def lin_np(x_arr, key):
        if key + ".scales" in p:
            y = mx.quantized_matmul(
                x_arr, p[key], scales=p[key + ".scales"], biases=p.get(key + ".biases"),
                transpose=True, group_size=q_gs, bits=q_bits, mode=q_mode,
            )
        else:
            y = x_arr @ p[key].T
        return y.astype(mx.float32)

    updates = {}
    layer_overrides: dict[int, dict[str, Any]] = {}
    clustered_heads = 0
    clustered_mlps = 0

    for i, layer in enumerate(runtime.layers):
        if "deltanet" in layer and f"deltanet.{i}.qkv_weight" in p:
            prefix = f"deltanet.{i}."
            dc = layer["deltanet"]
            vh, vd = int(dc["value_heads"]), int(dc["value_head_dimension"])
            if vh >= cluster_count and vh % cluster_count == 0:
                ctx = np.asarray(captures[prefix + "context"].astype(mx.float32)).reshape(-1, vh, vd)
                e_head = np.sum(ctx ** 2, axis=-1)
                h_clusters = _balanced_spectral_partition(e_head, cluster_count)
                assign = np.zeros(vh, dtype=np.int32)
                scales = np.zeros(cluster_count, dtype=np.float32)
                for c_idx, h_idx in enumerate(h_clusters):
                    assign[h_idx] = c_idx
                    scales[c_idx] = max(float(np.mean(np.sum(e_head[:, h_idx], axis=-1))), 1e-8)
                updates[prefix + "head_cluster_assign"] = mx.array(assign, dtype=mx.int32)
                updates[prefix + "head_cluster_scales"] = mx.array(scales, dtype=scale_dtype)
                layer_overrides.setdefault(i, {}).setdefault("deltanet", {})["head_cluster_count"] = int(cluster_count)
                clustered_heads += 1
        elif "attention" in layer:
            prefix = f"attention.{i}."
            ac = layer["attention"]
            qh, dh = int(ac["query_heads"]), int(ac["head_dimension"])
            if qh >= cluster_count and qh % cluster_count == 0:
                ctx = np.asarray(captures[prefix + "context"].astype(mx.float32)).reshape(-1, qh, dh)
                e_head = np.sum(ctx ** 2, axis=-1)
                h_clusters = _balanced_spectral_partition(e_head, cluster_count)
                assign = np.zeros(qh, dtype=np.int32)
                scales = np.zeros(cluster_count, dtype=np.float32)
                for c_idx, h_idx in enumerate(h_clusters):
                    assign[h_idx] = c_idx
                    scales[c_idx] = max(float(np.mean(np.sum(e_head[:, h_idx], axis=-1))), 1e-8)
                updates[prefix + "head_cluster_assign"] = mx.array(assign, dtype=mx.int32)
                updates[prefix + "head_cluster_scales"] = mx.array(scales, dtype=scale_dtype)
                layer_overrides.setdefault(i, {}).setdefault("attention", {})["head_cluster_count"] = int(cluster_count)
                clustered_heads += 1

        m_prefix = f"mlp.{i}."
        if m_prefix + "gate_weight" in p:
            if m_prefix + "cluster_scales" not in p:
                x_m = captures[m_prefix + "normalized"]
                g = lin_np(x_m, m_prefix + "gate_weight")
                u = lin_np(x_m, m_prefix + "up_weight")
                act = (g * mx.sigmoid(g)) * u
                mx.eval(act)
                act_np = np.asarray(act, dtype=np.float32)
                m_units = int(act_np.shape[1])
                if m_units >= cluster_count and m_units % cluster_count == 0:
                    e_neur = act_np ** 2
                    n_clusters = _balanced_spectral_partition(e_neur, cluster_count)
                    order = np.concatenate(n_clusters)
                    act_ord = act_np[:, order].reshape(act_np.shape[0], cluster_count, -1)
                    c_scales = np.maximum(np.mean(np.sum(act_ord ** 2, axis=-1), axis=0), 1e-8).astype(np.float32)
                    updates[m_prefix + "cluster_indices"] = mx.array(order, dtype=mx.int32)
                    updates[m_prefix + "cluster_scales"] = mx.array(c_scales, dtype=scale_dtype)
                    layer_overrides.setdefault(i, {}).setdefault("mlp", {})["cluster_count"] = int(cluster_count)
                    clustered_mlps += 1
                mx.clear_cache()
            else:
                clustered_mlps += 1

    mx.eval(updates)
    fitted = runtime.with_parameters(updates, layer_overrides=layer_overrides)
    return MLXFitResult(fitted, updates, {
        "kind": "whole_model_spectral_coactivation_clusters",
        "cluster_count": int(cluster_count),
        "clustered_sequence_mixers": clustered_heads,
        "clustered_mlps": clustered_mlps,
        "total_layers": layer_count,
        "mlx_enable_tf32": os.environ.get("MLX_ENABLE_TF32", "backend_default"),
    })


def allocate_waterfill_bandwidth_schedule(
    runtime: Any,
    batches: Sequence[Mapping[str, Any]],
    *,
    target_bytes_removed: int | None = None,
    target_bandwidth_ratio: float | None = None,
    deltanet_layer_indices: Sequence[int] | None = None,
    mlp_layer_indices: Sequence[int] | None = None,
    carrier_rank_step: int = 32,
    carrier_min_rank: int = 32,
    mlp_rank_step: int = 1024,
    mlp_min_rank: int = 6144,
    fisher_max_tokens: int = 16,
    fisher_estimator: str = "hutchinson",
    fisher_probes: int = 8,
    captures: Mapping[str, Any] | None = None,
    fisher_diagonal: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified KKT Pullback-Fisher water-filling priced in actual memory bytes streamed per token.

    Jointly allocates GatedDeltaNet carrier ranks (8 B/scalar fp32 state read+write minus
    carrier_basis weight read) and SwiGLU MLP intermediate widths (packed weight + scale/bias
    bytes/scalar) under a single hardware Lagrange multiplier ``mu_bytes`` (distortion per
    byte/token saved), directly maximizing decode throughput on bandwidth-bound Apple Silicon.
    """
    mx = _mx()
    _rank(carrier_rank_step, 2048, "carrier_rank_step")
    _rank(carrier_min_rank, 2048, "carrier_min_rank")
    _rank(mlp_rank_step, 16384, "mlp_rank_step")
    _rank(mlp_min_rank, 16384, "mlp_min_rank")
    p = runtime.parameters
    d_indices = tuple(
        (i for i, layer in enumerate(runtime.layers) if "deltanet" in layer and f"deltanet.{i}.qkv_weight" in p)
        if deltanet_layer_indices is None else deltanet_layer_indices
    )
    m_indices = tuple(
        (i for i in range(len(runtime.layers)) if f"mlp.{i}.gate_weight" in p)
        if mlp_layer_indices is None else mlp_layer_indices
    )
    if not d_indices and not m_indices:
        raise ValueError("bandwidth water-filling requires at least one deltanet or MLP layer")

    d_sites = [s for l in d_indices for s in (f"deltanet.{l}.output", f"deltanet.{l}.q", f"deltanet.{l}.k")]
    m_out_sites = [f"mlp.{l}.output" for l in m_indices]
    m_norm_sites = [f"mlp.{l}.normalized" for l in m_indices]
    fisher_sites = [f"deltanet.{l}.output" for l in d_indices] + [s for l in d_indices for s in (f"deltanet.{l}.q", f"deltanet.{l}.k")] + m_out_sites
    needed_caps = d_sites + m_out_sites + m_norm_sites
    if captures is None or any(s not in captures for s in needed_caps):
        captures = capture_runtime_rows(runtime, batches, needed_caps)
    if fisher_diagonal is None or any(s not in fisher_diagonal for s in fisher_sites):
        fisher_diagonal = _resolve_fisher_diagonal(
            runtime, batches, fisher_sites,
            fisher_estimator=fisher_estimator, fisher_max_tokens=fisher_max_tokens, fisher_probes=fisher_probes,
        )

    quant = runtime.config.get("quantization") or {}
    q_gs, q_bits, q_mode = (int(quant.get("group_size", 64)), int(quant.get("bits", 4)),
                            str(quant.get("mode", "affine")))

    def dense(key):
        if key + ".scales" in p:
            return mx.dequantize(p[key], scales=p[key + ".scales"], biases=p.get(key + ".biases"),
                                 group_size=q_gs, bits=q_bits, mode=q_mode).astype(mx.float32)
        return p[key].astype(mx.float32)

    def _dtype_bytes(dt):
        s = str(dt)
        if "float32" in s:
            return 4.0
        if "float16" in s or "bfloat16" in s:
            return 2.0
        return 2.0

    total_exact_bytes = 0
    carrier_specs = {}
    for l in d_indices:
        prefix = f"deltanet.{l}."
        if prefix + "carrier_basis" in p:
            raise ValueError("bandwidth water-filling requires unreduced deltanet carriers")
        dc = runtime.layers[l]["deltanet"]
        kh, vh = int(dc["key_heads"]), int(dc["value_heads"])
        kd, vd = int(dc["key_head_dimension"]), int(dc["value_head_dimension"])
        basis_dt = p.get(prefix + "qkv_weight.scales", p[prefix + "qkv_weight"]).dtype
        basis_b = _dtype_bytes(basis_dt)
        # fp32 recurrent state S is both read and written each token: 8 bytes per state scalar.
        exact_b = int(round(8.0 * vh * vd * kd))
        total_exact_bytes += exact_b

        y = np.asarray(captures[prefix + "output"].astype(mx.float32), dtype=np.float64)
        f_out = np.maximum(np.asarray(fisher_diagonal[prefix + "output"].astype(mx.float32), dtype=np.float64), 1e-12)
        omega = max(float(np.mean(np.sum((y * y) * f_out[None, :], axis=1))), 1e-12)

        q_unit = captures[prefix + "q"].astype(mx.float32).reshape((-1, kh, kd)) * math.sqrt(float(kd))
        k = captures[prefix + "k"].astype(mx.float32).reshape((-1, kh, kd))
        fq_unit = mx.maximum(
            mx.array(fisher_diagonal[prefix + "q"], dtype=mx.float32).reshape((kh, kd)) / float(kd),
            1e-12,
        )
        fk = mx.maximum(mx.array(fisher_diagonal[prefix + "k"], dtype=mx.float32).reshape((kh, kd)), 1e-12)
        n_rows = float(q_unit.shape[0])
        head_evs = []
        for h in range(kh):
            qh, kh_rows = q_unit[:, h, :], k[:, h, :]
            cov_q = (qh.T @ qh) / n_rows
            cov_k = (kh_rows.T @ kh_rows) / n_rows
            joint_mean = mx.maximum(0.5 * (mx.mean(fq_unit[h]) + mx.mean(fk[h])), 1e-12)
            wq = fq_unit[h] / joint_mean
            wk = fk[h] / joint_mean
            cq_w = cov_q * mx.sqrt(wq)[None, :]
            ck_w = cov_k * mx.sqrt(wk)[None, :]
            sum_w = cq_w + ck_w
            gram = 0.5 * (sum_w @ sum_w.T + cq_w @ cq_w.T + ck_w @ ck_w.T)
            head_evs.append(mx.linalg.eigvalsh((gram + gram.T) * 0.5, stream=mx.cpu))
        mx.eval(head_evs)
        ev_sum = sum(np.maximum(np.asarray(ev, dtype=np.float64)[::-1], 0.0) for ev in head_evs)
        ev_sum /= max(float(ev_sum.sum()), 1e-12)
        tail = np.zeros(kd + 1, dtype=np.float64)
        tail[:kd] = 1.0 - np.concatenate([[0.0], np.cumsum(ev_sum[:-1])])
        raw_cands = sorted({*(r for r in range(carrier_min_rank, kd + 1, carrier_rank_step) if r <= kd), kd})
        # Exclude factorizations whose basis read costs >= state read+write saved.
        cands = [
            r for r in raw_cands
            if r == kd or int(round(8.0 * vh * vd * (kd - r) - basis_b * kh * kd * r)) > 0
        ]
        carrier_specs[l] = {
            "omega": omega,
            "kd": kd,
            "vh_vd": vh * vd,
            "kh_kd_b": basis_b * kh * kd,
            "exact_bytes": exact_b,
            "tail": tail,
            "candidates": cands,
        }

    mlp_specs = {}
    for l in m_indices:
        prefix = f"mlp.{l}."
        gw, uw, dw = (dense(prefix + k) for k in ("gate_weight", "up_weight", "down_weight"))
        m_full, hidden = int(gw.shape[0]), int(gw.shape[1])
        if prefix + "gate_weight.scales" in p:
            sc_b = _dtype_bytes(p[prefix + "gate_weight.scales"].dtype)
            has_bias = (prefix + "gate_weight.biases") in p
            bytes_per_scalar = (q_bits / 8.0) + (sc_b * (2.0 if has_bias else 1.0)) / float(q_gs)
        else:
            bytes_per_scalar = _dtype_bytes(p[prefix + "gate_weight"].dtype)
        bytes_per_neuron = 3.0 * hidden * bytes_per_scalar
        exact_b = int(round(m_full * bytes_per_neuron))
        total_exact_bytes += exact_b

        x = captures[prefix + "normalized"].astype(mx.float32)
        y = np.asarray(captures[prefix + "output"].astype(mx.float32), dtype=np.float64)
        f_out = np.maximum(np.asarray(fisher_diagonal[prefix + "output"].astype(mx.float32), dtype=np.float64), 1e-12)
        omega = max(float(np.mean(np.sum((y * y) * f_out[None, :], axis=1))), 1e-12)

        g = x @ gw.T
        u = x @ uw.T
        act = (g * mx.sigmoid(g)) * u
        mx.eval(act, dw)
        act_np = np.asarray(act, dtype=np.float64)
        dw_np = np.asarray(dw, dtype=np.float64)
        f_norm = f_out / max(float(np.mean(f_out)), 1e-12)
        col_f = np.sum(f_norm[:, None] * (dw_np ** 2), axis=0)
        imp = _conditional_swiglu_importance(act_np / math.sqrt(max(act_np.shape[0], 1)), col_f, 0.25)
        imp_sorted = np.sort(imp)[::-1]
        imp_sorted /= max(float(imp_sorted.sum()), 1e-12)
        tail = np.zeros(m_full + 1, dtype=np.float64)
        tail[:m_full] = 1.0 - np.concatenate([[0.0], np.cumsum(imp_sorted[:-1])])
        cands = sorted({*(k for k in range(mlp_min_rank, m_full + 1, mlp_rank_step) if k <= m_full), m_full})
        mlp_specs[l] = {
            "omega": omega,
            "m_full": m_full,
            "bytes_per_neuron": bytes_per_neuron,
            "exact_bytes": exact_b,
            "tail": tail,
            "candidates": cands,
        }
        mx.clear_cache()

    if target_bytes_removed is None:
        if target_bandwidth_ratio is None:
            raise ValueError("Specify target_bytes_removed or target_bandwidth_ratio")
        ratio = float(target_bandwidth_ratio)
        if not 0.0 < ratio < 1.0:
            raise ValueError("target_bandwidth_ratio must lie in (0, 1)")
        target_bytes_removed = int(round(total_exact_bytes * (1.0 - ratio)))
    else:
        _rank(target_bytes_removed, 2**31 - 1, "target_bytes_removed")

    def _carrier_saved(s, r):
        if r == s["kd"]:
            return 0
        return int(round(8.0 * s["vh_vd"] * (s["kd"] - r) - s["kh_kd_b"] * r))

    def _mlp_saved(s, k):
        return int(round(s["bytes_per_neuron"] * (s["m_full"] - k)))

    def evaluate_mu(mu: float):
        d_alloc, m_alloc = {}, {}
        total_saved = 0
        total_dist = 0.0
        for l in d_indices:
            s = carrier_specs[l]
            omega = s["omega"]
            best_r = min(s["candidates"], key=lambda r: omega * s["tail"][r] - mu * _carrier_saved(s, r))
            saved = _carrier_saved(s, best_r)
            dist = omega * s["tail"][best_r]
            d_alloc[l] = {
                "carrier_rank": int(best_r),
                "full_carrier_dimension": int(s["kd"]),
                "omega": float(omega),
                "bytes_saved_per_token": int(saved),
                "fisher_distortion": float(dist),
            }
            total_saved += saved
            total_dist += float(dist)
        for l in m_indices:
            s = mlp_specs[l]
            omega = s["omega"]
            best_k = min(s["candidates"], key=lambda k: omega * s["tail"][k] - mu * _mlp_saved(s, k))
            saved = _mlp_saved(s, best_k)
            dist = omega * s["tail"][best_k]
            m_alloc[l] = {
                "intermediate_rank": int(best_k),
                "full_intermediate_size": int(s["m_full"]),
                "omega": float(omega),
                "bytes_saved_per_token": int(saved),
                "fisher_distortion": float(dist),
            }
            total_saved += saved
            total_dist += float(dist)
        return total_saved, total_dist, d_alloc, m_alloc

    max_saved, _, _, _ = evaluate_mu(1e9)
    if target_bytes_removed > max_saved:
        raise ValueError(f"target_bytes_removed ({target_bytes_removed}) exceeds max achievable ({max_saved})")
    lo, hi = 0.0, 1e-9
    while evaluate_mu(hi)[0] < target_bytes_removed:
        hi *= 2.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if evaluate_mu(mid)[0] < target_bytes_removed:
            lo = mid
        else:
            hi = mid
    saved, dist, d_alloc, m_alloc = evaluate_mu(hi)
    return {
        "kind": "kkt_pullback_fisher_unified_bandwidth_schedule",
        "total_exact_bytes_per_token": int(total_exact_bytes),
        "target_bytes_removed_per_token": int(target_bytes_removed),
        "achieved_bytes_removed_per_token": int(saved),
        "achieved_bandwidth_ratio": float((total_exact_bytes - saved) / max(total_exact_bytes, 1)),
        "total_fisher_distortion": float(dist),
        "lagrange_multiplier_mu_bytes": float(hi),
        "deltanet_layers": d_alloc,
        "mlp_layers": m_alloc,
    }


__all__ = [
    "MLXMoments", "MLXFitResult", "weighted_moments", "capture_runtime_rows",
    "capture_empirical_token_fisher", "capture_hutchinson_model_fisher", "capture_parameter_fisher",
    "anchored_ridge", "fit_reduced_attention",
    "fit_chart_attention", "fit_reduced_deltanet", "fit_chart_deltanet", "fit_coalesced_deltanet",
    "fit_deltanet_carrier_basis", "allocate_waterfill_deltanet_carrier_ranks",
    "fit_bottleneck_swiglu", "allocate_waterfill_mlp_intermediates", "allocate_waterfill_bandwidth_schedule",
    "fit_all_clusters", "fit_chart_mlp", "optimize_trajectory",
    "allocate_waterfill_attention_ranks", "allocate_waterfill_joint_ranks",
]
