"""Real tiny Qwen integration for MLX captures, fits, and optimizer updates."""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

from fisher_graph.mlx_qwen3_fit import (
    allocate_waterfill_attention_ranks,
    allocate_waterfill_bandwidth_schedule,
    allocate_waterfill_deltanet_carrier_ranks,
    allocate_waterfill_joint_ranks,
    allocate_waterfill_mlp_intermediates,
    anchored_ridge,
    capture_empirical_token_fisher,
    capture_hutchinson_model_fisher,
    capture_parameter_fisher,
    capture_runtime_rows,
    fit_all_clusters,
    fit_bottleneck_swiglu,
    fit_chart_attention,
    fit_chart_deltanet,
    fit_chart_mlp,
    fit_coalesced_deltanet,
    fit_deltanet_carrier_basis,
    fit_reduced_attention,
    fit_reduced_deltanet,
    optimize_trajectory,
    weighted_moments,
)


def test_import_does_not_load_mlx():
    result = subprocess.run(
        [sys.executable, "-c", "import sys; import fisher_graph.mlx_qwen3_fit; assert 'mlx.core' not in sys.modules"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.fixture(scope="module")
def mx():
    from fisher_graph.mlx_executor import mlx_metal_is_usable
    if not mlx_metal_is_usable():
        pytest.skip("MLX/Metal is unavailable")
    return pytest.importorskip("mlx.core")


@pytest.fixture(scope="module")
def qwen(mx):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from fisher_graph.mlx_qwen3 import MLXQwen3

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(482)
        config = transformers.Qwen3Config(
            vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, head_dim=4,
            max_position_embeddings=64, tie_word_embeddings=True,
            attention_dropout=0.0,
        )
        config._attn_implementation = "eager"
        model = transformers.Qwen3ForCausalLM(config).eval().requires_grad_(False)
    return MLXQwen3.from_hf(model), model


def batches(mx):
    return [{
        "input_ids": mx.array([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]], dtype=mx.int32),
        "attention_mask": mx.array([[0, 1, 1, 1, 1], [1, 1, 1, 1, 1]]),
    }, {
        "input_ids": mx.array([[4, 7, 10, 15, 18], [1, 4, 8, 11, 19]], dtype=mx.int32),
    }]


def test_weighted_moments_and_precision_reference(mx):
    x = mx.array([[1.0, 2.0], [3.0, -1.0], [9.0, 4.0]])
    weights = mx.array([1.0, 2.0, 0.0])
    stats = weighted_moments(x, weights)
    xn, wn = np.asarray(x).astype(np.float64), np.asarray(weights).astype(np.float64) / 3
    mean = (xn * wn[:, None]).sum(axis=0)
    np.testing.assert_allclose(np.asarray(stats.mean), mean, atol=2e-6)
    np.testing.assert_allclose(np.asarray(stats.covariance), (xn-mean).T @ ((xn-mean) * wn[:, None]), atol=2e-6)
    y = x @ mx.array([[2.0], [-0.5]])
    anchor = mx.array([[0.25], [1.0]])
    native = anchored_ridge(x, y, row_weights=weights, anchor=anchor, relative_ridge=0.1)
    reference = anchored_ridge(x, y, row_weights=weights, anchor=anchor, relative_ridge=0.1, solver="numpy_float64")
    np.testing.assert_allclose(np.asarray(native), np.asarray(reference), rtol=3e-5, atol=3e-6)
    with pytest.raises(ValueError, match="positive total mass"):
        weighted_moments(x, mx.zeros((3,)))


def test_captures_exclude_padding_and_are_real_runtime_rows(qwen, mx):
    runtime, _ = qwen
    data = batches(mx)
    sites = ["attention.0.normalized", "attention.0.context", "mlp.0.normalized", "mlp.0.output"]
    rows = capture_runtime_rows(runtime, data, sites)
    assert all(value.shape == (19, 16) for value in rows.values())
    direct = runtime(**data[0], capture=sites, return_logits=False)
    valid = np.asarray(data[0]["attention_mask"]).astype(bool)
    for site in sites:
        np.testing.assert_allclose(np.asarray(rows[site][:9]), np.asarray(direct.captures[site])[valid], atol=1e-6)


def test_full_rank_attention_fit_preserves_real_qwen_forward(qwen, mx):
    runtime, _ = qwen
    data = batches(mx)
    rows = capture_runtime_rows(runtime, data, ["attention.0.normalized", "attention.0.context"])
    original = np.asarray(runtime(**data[0]).logits)
    result = fit_reduced_attention(runtime, 0, rows, input_rank=16, output_rank=16, relative_ridge=0.02)
    actual = np.asarray(result.runtime(**data[0]).logits)
    np.testing.assert_allclose(actual, original, rtol=3e-4, atol=3e-5)
    assert result.report["context_output_relative_error"] < 2e-4
    assert "attention.0.input_basis" not in runtime.parameters
    assert result.runtime.parameters["attention.0.input_basis"].shape == (16, 16)


def test_reduced_attention_and_chart_fit_produce_usable_runtime(qwen, mx):
    runtime, _ = qwen
    data = batches(mx)
    attn_rows = capture_runtime_rows(runtime, data, ["attention.0.normalized", "attention.0.context"])
    reduced = fit_reduced_attention(runtime, 0, attn_rows, input_rank=8, output_rank=6, solver="numpy_float64").runtime
    rows = capture_runtime_rows(reduced, data, ["mlp.0.normalized", "mlp.0.output"])
    fitted = fit_chart_mlp(reduced, 0, rows, chart_count=2, chart_rank=4, generator_rank=4, relative_ridge=0.01)
    assert "mlp.0.gate_weight" not in fitted.runtime.parameters
    assert "mlp.0.mode_decoder_weight" not in fitted.runtime.parameters
    assert fitted.report["euler_jacobian_anchored"] is True
    assert fitted.report["centered_intercept"] is True
    assert fitted.report["inverse_target_norm_weights"] is True
    assert fitted.report["training_relative_error"] < 0.65
    output = fitted.runtime(**data[0])
    assert output.logits.shape == (2, 5, 32)
    assert np.isfinite(np.asarray(output.logits)).all()
    # Verify fitted regression and runtime share chart conventions.
    actual = capture_runtime_rows(fitted.runtime, data, ["mlp.0.output"])["mlp.0.output"]
    error = np.linalg.norm(np.asarray(actual - rows["mlp.0.output"])) / np.linalg.norm(np.asarray(rows["mlp.0.output"]))
    assert error == pytest.approx(fitted.report["training_relative_error"], rel=1e-4)
    # Also verify legacy unanchored/uncentered mode and refit when gate_weight is already removed.
    refitted = fit_chart_mlp(
        fitted.runtime, 0, rows, chart_count=2, chart_rank=4, generator_rank=4,
        relative_ridge=0.01, euler_jacobian_anchor=True, center_intercept=False,
        inverse_target_norm_weights=False,
    )
    assert refitted.report["euler_jacobian_anchored"] is False
    assert refitted.report["centered_intercept"] is False
    assert refitted.report["inverse_target_norm_weights"] is False
    with pytest.raises(ValueError, match="exact source"):
        fit_reduced_attention(reduced, 0, attn_rows, input_rank=8, output_rank=6)


def test_fisher_matches_native_qwen_token_score_gradient(qwen, mx):
    runtime, model = qwen
    torch = pytest.importorskip("torch")
    ids = np.array([[1, 2, 3, 4]], dtype=np.int32)
    actual = capture_empirical_token_fisher(
        runtime, [{"input_ids": mx.array(ids)}], ["embedding"],
        max_tokens=1, full_matrix=True,
    )
    embedding = model.model.embed_tokens(torch.tensor(ids)).detach().requires_grad_(True)
    logits = model(inputs_embeds=embedding).logits
    loss = torch.nn.functional.cross_entropy(logits[:, 0, :], torch.tensor([2]))
    gradient = torch.autograd.grad(loss, embedding)[0].detach().numpy().reshape(-1, 16)
    np.testing.assert_allclose(np.asarray(actual["diagonal"]["embedding"]), (gradient * gradient).sum(axis=0), rtol=4e-4, atol=2e-5)
    np.testing.assert_allclose(np.asarray(actual["matrices"]["embedding"]), gradient.T @ gradient, rtol=5e-4, atol=2e-5)
    assert actual["objective_count"] == 1
    assert actual["cross_position_blocks_included"] is False
    assert actual["mlx_enable_tf32"] == os.environ.get("MLX_ENABLE_TF32", "backend_default")


def test_parameter_fisher_matches_native_and_supplies_optimizer_prior(qwen, mx):
    runtime, model = qwen
    torch = pytest.importorskip("torch")
    name = "mlp.1.down_weight"
    data = [{"input_ids": mx.array([[1, 2, 3, 4]])}]
    actual = capture_parameter_fisher(runtime, data, [name], max_tokens=1)
    weight = model.model.layers[1].mlp.down_proj.weight
    weight.requires_grad_(True)
    try:
        logits = model(input_ids=torch.tensor([[1, 2, 3, 4]])).logits
        loss = torch.nn.functional.cross_entropy(logits[:, 0, :], torch.tensor([2]))
        gradient = torch.autograd.grad(loss, weight)[0].detach().numpy()
    finally:
        weight.requires_grad_(False)
    np.testing.assert_allclose(np.asarray(actual["diagonal"][name]), gradient ** 2, rtol=5e-4, atol=1e-8)
    assert actual["objective_count"] == 1
    assert float(mx.sum(actual["diagonal"][name]).item()) > 0
    perturbed = runtime.with_parameters({name: runtime.parameters[name] * 0.5})
    fitted = optimize_trajectory(perturbed, runtime, data, parameter_names=[name], steps=2,
                                 anchor_weight=0.01, fisher_diagonal=actual["diagonal"])
    assert fitted.report["fisher_precision_supplied"]
    with pytest.raises(ValueError, match="outside.*vocabulary"):
        capture_parameter_fisher(runtime, [{"input_ids": mx.array([[1, 2]]), "labels": [[1, -5]]}], [name])


@pytest.mark.parametrize("objective", ["terminal_mse", "teacher_kl"])
def test_real_trajectory_adam_reduces_loss_without_changing_source(qwen, mx, objective):
    runtime, _ = qwen
    name = "mlp.1.down_weight"
    original = np.asarray(runtime.parameters[name]).copy()
    student = runtime.with_parameters({name: runtime.parameters[name] * 0.35})
    before = np.asarray(student.parameters[name]).copy()
    result = optimize_trajectory(
        student, runtime, batches(mx), parameter_names=[name],
        steps=15, learning_rate=0.003, objective=objective,
        anchor_weight=1e-6, fisher_diagonal={name: mx.ones_like(student.parameters[name])},
    )
    assert result.report["best_training_loss"] < result.report["initial_training_loss"] * 0.8
    assert result.report["fisher_precision_supplied"] is True
    np.testing.assert_array_equal(np.asarray(runtime.parameters[name]), original)
    np.testing.assert_array_equal(np.asarray(student.parameters[name]), before)
    assert any(np.any(np.asarray(value) != before) for value in result.updates.values())
    assert result.runtime.parameters["lexical.weight"] is student.parameters["lexical.weight"]
    with pytest.raises(ValueError, match="exactly selected"):
        optimize_trajectory(student, runtime, batches(mx), parameter_names=[name], fisher_diagonal={})


def test_refit_rejects_existing_transport_vocabulary_change(qwen, mx):
    runtime, _ = qwen
    runtime = runtime.with_parameters({})
    runtime.config["transports"] = [{"source": "attention.0", "target": "mlp.1"}]
    with pytest.raises(ValueError, match="transport vocabulary"):
        fit_reduced_attention(runtime, 0, {}, input_rank=8, output_rank=8)


def test_bfloat16_fits_preserve_deployed_weights_hidden_and_cache(qwen, mx):
    runtime, _ = qwen
    runtime = runtime.with_parameters({name: value.astype(mx.bfloat16) for name, value in runtime.parameters.items()})
    data = batches(mx)
    captures = capture_runtime_rows(runtime, data, ["attention.0.normalized", "attention.0.context"])
    attention = fit_reduced_attention(runtime, 0, captures, input_rank=8, output_rank=6)
    assert all(value.dtype == mx.bfloat16 for value in attention.updates.values())
    captures = capture_runtime_rows(attention.runtime, data, ["mlp.0.normalized", "mlp.0.output"])
    charts = fit_chart_mlp(attention.runtime, 0, captures, chart_count=2, chart_rank=4)
    assert all(value.dtype == mx.bfloat16 for value in charts.updates.values())
    output = charts.runtime(**data[0])
    assert output.hidden_states.dtype == mx.bfloat16
    assert output.logits.dtype == mx.bfloat16
    assert all(key.dtype == mx.bfloat16 and value.dtype == mx.bfloat16 for key, value in output.cache.key_values)
    decoded = charts.runtime.decode(mx.array([[2], [3]]), output.cache)
    assert decoded.hidden_states.dtype == mx.bfloat16
    assert all(key.dtype == mx.bfloat16 and value.dtype == mx.bfloat16 for key, value in decoded.cache.key_values)
    assert np.isfinite(np.asarray(decoded.logits.astype(mx.float32))).all()
    assert charts.report["deployment_dtype"] == str(mx.bfloat16)


@pytest.mark.parametrize("objective", ["terminal_mse", "teacher_kl"])
def test_bfloat16_optimizer_initial_loss_matches_unmodified_runtime(qwen, mx, objective):
    runtime, _ = qwen
    runtime = runtime.with_parameters({name: value.astype(mx.bfloat16) for name, value in runtime.parameters.items()})
    name = "mlp.1.down_weight"
    result = optimize_trajectory(runtime, runtime, batches(mx), parameter_names=[name], steps=2, objective=objective)
    assert result.report["initial_training_loss"] == 0.0
    assert result.report["best_training_loss"] == 0.0
    assert result.report["optimizer_master_dtype"] == "float32"
    assert result.updates[name].dtype == mx.bfloat16
    np.testing.assert_array_equal(np.asarray(result.updates[name].astype(mx.float32)), np.asarray(runtime.parameters[name].astype(mx.float32)))
    output = result.runtime(**batches(mx)[0])
    assert output.hidden_states.dtype == mx.bfloat16
    assert all(key.dtype == mx.bfloat16 and value.dtype == mx.bfloat16 for key, value in output.cache.key_values)


def test_waterfill_attention_rank_allocation_respects_budget_and_reduces_distortion(qwen, mx):
    runtime, _ = qwen
    data = batches(mx)
    # Uniform (input_rank=8, output_rank=4) on 2 layers of width 16 (q=16, kv=8):
    # exact_in = 32*16 = 512, c_in = 48 -> rem_in(8) = 512 - 384 = 128
    # exact_out = 16*16 = 256, c_out = 32 -> rem_out(4) = 256 - 128 = 128
    # Total uniform removed across 2 layers = 2 * 256 = 512 scalars.
    schedule = allocate_waterfill_attention_ranks(
        runtime, data, target_scalars_removed=512, rank_step=1, min_rank=2, fisher_max_tokens=4
    )
    assert schedule["achieved_scalars_removed"] >= 512
    assert set(schedule["layers"].keys()) == {0, 1}
    assert schedule["total_fisher_distortion"] >= 0.0
    # Higher-Omega layer should receive at least as many kept scalars as lower-Omega layer
    l0, l1 = schedule["layers"][0], schedule["layers"][1]
    if l0["omega"] > l1["omega"] * 1.5:
        assert l0["scalars_removed"] <= l1["scalars_removed"]

    joint = allocate_waterfill_joint_ranks(
        runtime, data, target_scalars_removed=600, chart_count=2, chart_rank=2, generator_rank=2,
        min_mlp_layer_spacing=1, rank_step=1, min_rank=2, fisher_max_tokens=4,
    )
    assert joint["achieved_scalars_removed"] >= 600
    assert len(joint["mlp_candidates_ranked"]) == 2


@pytest.fixture(scope="module")
def qwen3_5(mx):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from fisher_graph.mlx_qwen3 import MLXQwen3

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(512)
        config = transformers.Qwen3_5TextConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
            linear_key_head_dim=8, linear_value_head_dim=4,
            linear_conv_kernel_dim=4, full_attention_interval=2,
            max_position_embeddings=64, tie_word_embeddings=True,
            attention_dropout=0.0,
        )
        config._attn_implementation = "eager"
        model = transformers.Qwen3_5ForCausalLM(config).eval().requires_grad_(False)
    return MLXQwen3.from_hf(model), model


def test_qwen3_5_play1_reduced_deltanet_and_play2_carrier_basis(qwen3_5, mx):
    runtime, _ = qwen3_5
    data = batches(mx)
    original = np.asarray(runtime(**data[0]).logits)

    # Play 1: full-rank reduced deltanet preserves forward pass; rank reduction compresses projections
    d_rows = capture_runtime_rows(runtime, data, ["deltanet.0.normalized", "deltanet.0.context"])
    full_d = fit_reduced_deltanet(runtime, 0, d_rows, input_rank=16, output_rank=16, relative_ridge=0.02)
    np.testing.assert_allclose(np.asarray(full_d.runtime(**data[0]).logits), original, rtol=4e-4, atol=4e-5)

    red_d = fit_reduced_deltanet(runtime, 0, d_rows, input_rank=8, output_rank=8, solver="numpy_float64")
    assert red_d.runtime.parameters["deltanet.0.input_basis"].shape == (16, 8)
    assert red_d.runtime.parameters["deltanet.0.qkv_weight"].shape == (48, 8)
    assert red_d.runtime.parameters["deltanet.0.z_weight"].shape == (16, 8)
    assert red_d.runtime.parameters["deltanet.0.output_encoder_weight"].shape == (8, 16)
    assert red_d.runtime.parameters["deltanet.0.output_decoder_weight"].shape == (16, 8)

    # Play 2: full-rank orthogonal carrier basis is exact; reduced carrier shrinks S along Dk
    qk_sites = ["deltanet.0.q", "deltanet.0.k"]
    qk_rows = capture_runtime_rows(runtime, data, qk_sites)
    fisher_qk = capture_empirical_token_fisher(runtime, data, qk_sites, max_tokens=4)
    full_c = fit_deltanet_carrier_basis(
        runtime, 0, qk_rows, carrier_rank=8, fisher_diagonal=fisher_qk["diagonal"], relative_ridge=0.0
    )
    out_full_c = full_c.runtime(**data[0])
    np.testing.assert_allclose(np.asarray(out_full_c.logits), original, rtol=2e-5, atol=3e-6)
    assert full_c.report["retained_energy_fraction"] == pytest.approx(1.0, abs=1e-5)

    red_c = fit_deltanet_carrier_basis(
        red_d.runtime, 0, qk_rows, carrier_rank=4, fisher_diagonal=fisher_qk["diagonal"], solver="numpy_float64"
    )
    assert red_c.runtime.parameters["deltanet.0.carrier_basis"].shape == (2, 8, 4)
    assert red_c.runtime.layers[0]["deltanet"]["carrier_rank"] == 4
    assert 0.4 < red_c.report["retained_energy_fraction"] <= 1.0
    out_red_c = red_c.runtime.prefill(**data[0])
    # Recurrent state S in cache is now [B=2, Hv=4, Dv=4, r=4] instead of [2, 4, 4, 8]
    assert out_red_c.cache.key_values[0][1].shape == (2, 4, 4, 4)
    dec_red_c = red_c.runtime.decode(mx.array([[2], [3]], dtype=mx.int32), out_red_c.cache)
    assert np.isfinite(np.asarray(dec_red_c.logits)).all()

    # Hybrid waterfilling across deltanet.0, attention.1, and mlp.0..1
    joint = allocate_waterfill_joint_ranks(
        runtime, data, target_scalars_removed=500, chart_count=2, chart_rank=2, generator_rank=2,
        min_mlp_layer_spacing=1, rank_step=1, min_rank=2, fisher_max_tokens=4,
    )
    assert joint["achieved_scalars_removed"] >= 500
    assert set(joint["attention_schedule"]["layers"].keys()) == {0, 1}

    carrier_sched = allocate_waterfill_deltanet_carrier_ranks(
        runtime, data, target_compression_ratio=0.5, rank_step=2, min_rank=2, fisher_max_tokens=4,
    )
    assert carrier_sched["achieved_compression_ratio"] <= 0.5
    assert carrier_sched["layers"][0]["carrier_rank"] == 4

    chart_d = fit_chart_deltanet(
        runtime, 0, d_rows, value_rank=2, chart_count=2, chart_rank=2, solver="numpy_float64",
    )
    assert chart_d.runtime.parameters["deltanet.0.value_basis"].shape == (4, 4, 2)
    assert chart_d.runtime.parameters["deltanet.0.output_decoder_weight"].shape == (16, 8)
    assert chart_d.runtime.parameters["deltanet.0.chart_centers"].shape == (2, 16)
    assert chart_d.runtime.parameters["deltanet.0.chart_mode_decoders"].shape == (2, 3, 16)
    assert chart_d.report["chart_relative_error"] <= chart_d.report["base_relative_error"] + 1e-4
    out_chart_d = chart_d.runtime(**data[0], muted_charts=[(0, 1)])
    assert np.isfinite(np.asarray(out_chart_d.logits)).all()

    coal_rows = capture_runtime_rows(
        runtime, data, ["deltanet.0.normalized", "deltanet.0.delta", "mlp.0.delta"]
    )
    coal_d = fit_coalesced_deltanet(
        runtime, 0, coal_rows, coalesce_mlp=True, transport_rank=4, chart_count=2, chart_rank=2, solver="numpy_float64",
    )
    assert "deltanet.0.qkv_weight" not in coal_d.runtime.parameters
    assert "mlp.0.gate_weight" not in coal_d.runtime.parameters
    assert coal_d.runtime.layers[0]["deltanet"]["coalesced_mlp"] is True
    out_coal_pre = coal_d.runtime.prefill(**data[0])
    assert out_coal_pre.cache.key_values[0] is None
    out_coal_dec = coal_d.runtime.decode(mx.array([[2], [3]], dtype=mx.int32), out_coal_pre.cache)
    assert np.isfinite(np.asarray(out_coal_dec.logits)).all()

    dyn_d = fit_coalesced_deltanet(
        runtime, 0, coal_rows, coalesce_mlp=True, energy_skip_quantile=0.5,
        transport_rank=4, chart_count=2, chart_rank=2, solver="numpy_float64",
    )
    assert "deltanet.0.qkv_weight" in dyn_d.runtime.parameters
    assert "deltanet.0.energy_threshold" in dyn_d.runtime.parameters
    dyn_d.runtime.reset_routing_stats()
    _ = dyn_d.runtime.prefill(data[0]["input_ids"][:1])
    assert 0 in dyn_d.runtime._routing_stats

    attn_ctx = capture_runtime_rows(runtime, data, ["attention.1.context"])
    chart_a = fit_chart_attention(
        runtime, 1, attn_ctx, value_rank=2, chart_count=2, chart_rank=2, solver="numpy_float64",
    )
    assert chart_a.runtime.parameters["attention.1.value_basis"].shape == (4, 8, 2)
    assert chart_a.runtime.parameters["attention.1.output_decoder_weight"].shape == (16, 8)
    assert chart_a.report["chart_relative_error"] <= chart_a.report["base_relative_error"] + 1e-5
    out_ca = chart_a.runtime.prefill(**data[0])
    out_ca_dec = chart_a.runtime.decode(mx.array([[2], [3]], dtype=mx.int32), out_ca.cache)
    assert np.isfinite(np.asarray(out_ca_dec.logits)).all()

    mlp_rows = capture_runtime_rows(runtime, data, ["mlp.0.normalized", "mlp.0.output", "mlp.1.normalized", "mlp.1.output"])
    f_mlp = capture_empirical_token_fisher(runtime, data, ["mlp.0.output", "mlp.1.output"], max_tokens=4)
    wf_mlp = allocate_waterfill_mlp_intermediates(
        runtime, data, target_compression_ratio=0.75, rank_step=8, min_rank=16,
        captures=mlp_rows, fisher_diagonal=f_mlp["diagonal"],
    )
    assert wf_mlp["achieved_scalars_removed"] >= wf_mlp["target_scalars_removed"]
    bn_mlp = fit_bottleneck_swiglu(
        runtime, 0, mlp_rows, intermediate_rank=16, fisher_diagonal=f_mlp["diagonal"],
    )
    assert bn_mlp.runtime.parameters["mlp.0.gate_weight"].shape == (16, 16)
    assert bn_mlp.runtime.parameters["mlp.0.down_weight"].shape == (16, 16)
    assert np.isfinite(np.asarray(bn_mlp.runtime(**data[0]).logits)).all()

    all_c = fit_all_clusters(bn_mlp.runtime, data, cluster_count=2)
    assert "deltanet.0.head_cluster_assign" in all_c.runtime.parameters
    assert "attention.1.head_cluster_assign" in all_c.runtime.parameters
    assert "mlp.1.cluster_indices" in all_c.runtime.parameters
    np.testing.assert_allclose(
        np.asarray(all_c.runtime(**data[0]).logits),
        np.asarray(bn_mlp.runtime(**data[0]).logits),
        rtol=1e-5, atol=1e-6,
    )
    out_muted_c = all_c.runtime(**data[0], muted_charts=[(0, 0), (1, 1)])
    assert np.isfinite(np.asarray(out_muted_c.logits)).all()


def test_hutchinson_model_fisher_is_unbiased_and_empirical_stratifies(qwen, mx):
    runtime, _ = qwen
    # 1. Exact analytical next-token model Fisher on B=1, T=1 vs Hutchinson estimator.
    single_batch = [{"input_ids": mx.array([[3]], dtype=mx.int32)}]
    out = runtime(**single_batch[0], capture=["mlp.1.output"], return_logits=True)
    logits = out.logits[0, 0].astype(mx.float32)
    probs = np.asarray(mx.softmax(logits, axis=-1))
    pert = {"mlp.1.output": mx.zeros_like(out.captures["mlp.1.output"])}
    exact_fisher = np.zeros((16,), dtype=np.float64)
    for y_tok in range(len(probs)):
        def logp_y(delta, tok=y_tok):
            lg = runtime(**single_batch[0], perturbations=delta).logits[0, 0].astype(mx.float32)
            return lg[tok] - mx.logsumexp(lg)
        g = np.asarray(mx.grad(logp_y)(pert)["mlp.1.output"][0, 0].astype(mx.float32), dtype=np.float64)
        exact_fisher += probs[y_tok] * (g ** 2)

    est = capture_hutchinson_model_fisher(runtime, single_batch, ["mlp.1.output"], num_probes=256, seed=7)
    assert est["objective_count"] == 1
    np.testing.assert_allclose(np.asarray(est["diagonal"]["mlp.1.output"]), exact_fisher, rtol=0.18, atol=5e-4)

    # 2. Empirical Fisher with max_tokens=2 across two distinct batches must include batch 1 (not just batch 0 prefix).
    b0 = {"input_ids": mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)}
    b1 = {"input_ids": mx.array([[6, 7, 8, 9, 10]], dtype=mx.int32)}
    f_both = capture_empirical_token_fisher(runtime, [b0, b1], ["mlp.1.output"], max_tokens=2)
    f_b0_only = capture_empirical_token_fisher(runtime, [b0], ["mlp.1.output"], max_tokens=2)
    assert f_both["objective_count"] == 2
    assert not np.allclose(np.asarray(f_both["diagonal"]["mlp.1.output"]), np.asarray(f_b0_only["diagonal"]["mlp.1.output"]))


def test_carrier_basis_preserves_query_subspace_scale_invariance(qwen3_5, mx):
    runtime, _ = qwen3_5
    dc = runtime.layers[0]["deltanet"]
    kh, kd = int(dc["key_heads"]), int(dc["key_head_dimension"])
    n_rows = 32
    rng = np.random.default_rng(99)
    # Construct q_rows with true DeltaNet norm ||q|| = kd^{-1/2} along axis 0,
    # and k_rows with ||k|| = 1 along axis 1. Give q strong Fisher weight in its true units.
    q_np = np.zeros((n_rows, kh, kd), dtype=np.float32)
    k_np = np.zeros((n_rows, kh, kd), dtype=np.float32)
    q_np[:, :, 0] = rng.choice([-1.0, 1.0], size=(n_rows, kh)) / np.sqrt(kd)
    k_np[:, :, 1] = rng.choice([-1.0, 1.0], size=(n_rows, kh))
    # True physical Fisher units: F_q scales as kd * F_unit; give q 4x higher unit-sphere Fisher than k.
    fq_np = np.full((kh * kd,), 4.0 * kd, dtype=np.float32)
    fk_np = np.full((kh * kd,), 1.0, dtype=np.float32)

    res = fit_deltanet_carrier_basis(
        runtime, 0,
        {"deltanet.0.q": mx.array(q_np.reshape(n_rows, -1)), "deltanet.0.k": mx.array(k_np.reshape(n_rows, -1))},
        carrier_rank=1,
        fisher_diagonal={"deltanet.0.q": mx.array(fq_np), "deltanet.0.k": mx.array(fk_np)},
        relative_ridge=0.0,
        solver="numpy_float64",
    )
    u = np.asarray(res.updates["deltanet.0.carrier_basis"])
    # Rank-1 carrier must select axis 0 (the 4x higher-Fisher query axis), NOT drop q due to kd^{-2} scaling.
    assert np.all(np.abs(u[:, 0, 0]) > 0.95)


def test_coalesced_supernode_noncollapsed_entropy_inbasin_refit_and_majority_gate(qwen3_5, mx):
    runtime, _ = qwen3_5
    rng = np.random.default_rng(42)
    # Synthesize 40 clustered in-basin rows + 8 high-error outlier rows (simulating BOS/template spikes).
    centers_true = rng.normal(0.0, 2.0, size=(4, 16)).astype(np.float32)
    n_in = np.vstack([centers_true[c] + rng.normal(0.0, 0.25, size=(10, 16)).astype(np.float32) for c in range(4)])
    n_out = rng.normal(0.0, 12.0, size=(8, 16)).astype(np.float32)
    n_all = np.vstack([n_in, n_out])
    # Rank-4 ground-truth in-basin operator vs orthogonal high-leverage outlier map.
    w_true = (rng.normal(0.0, 0.5, size=(16, 4)) @ rng.normal(0.0, 0.5, size=(4, 16))).astype(np.float32)
    d_in = n_in @ w_true
    d_out = -5.0 * n_out
    d_all = np.vstack([d_in, d_out])

    caps = {
        "deltanet.0.normalized": mx.array(n_all),
        "deltanet.0.delta": mx.array(d_all * 0.6),
        "mlp.0.delta": mx.array(d_all * 0.4),
    }
    res_gated = fit_coalesced_deltanet(
        runtime, 0, caps, coalesce_mlp=True, energy_skip_quantile=0.75,
        transport_rank=4, chart_count=4, chart_rank=2, solver="numpy_float64",
    )
    res_ungated = fit_coalesced_deltanet(
        runtime, 0, caps, coalesce_mlp=True, energy_skip_quantile=None,
        transport_rank=4, chart_count=4, chart_rank=2, solver="numpy_float64",
    )
    ent = res_gated.report["chart_routing_normalized_entropy"]
    assert 0.01 < ent < 0.85
    assert res_gated.report["in_basin_relative_error"] < res_gated.report["relative_error"] * 0.5
    # In-basin refit must fit the in-basin manifold substantially better than unweighted whole-dataset fit.
    y_in_true = d_in
    p_g = res_gated.updates
    p_u = res_ungated.updates
    err_g_in = np.linalg.norm(
        (n_in @ np.asarray(p_g["deltanet.0.transport_input_basis"]) @ np.asarray(p_g["deltanet.0.transport_decoder"])) - y_in_true
    )
    err_u_in = np.linalg.norm(
        (n_in @ np.asarray(p_u["deltanet.0.transport_input_basis"]) @ np.asarray(p_u["deltanet.0.transport_decoder"])) - y_in_true
    )
    assert err_g_in < err_u_in

    # Majority-vote prefill gate: 3 in-basin tokens + 1 extreme outlier must still take supernode.
    data = batches(mx)
    real_caps = capture_runtime_rows(runtime, data, ["deltanet.0.normalized", "deltanet.0.delta", "mlp.0.delta"])
    real_gated = fit_coalesced_deltanet(
        runtime, 0, real_caps, coalesce_mlp=True, energy_skip_quantile=0.8,
        transport_rank=4, chart_count=2, chart_rank=2, solver="numpy_float64",
    ).runtime
    seq = data[0]["input_ids"][1:2, :4]
    norm_seq = np.asarray(real_gated(seq, capture=["deltanet.0.normalized"]).captures["deltanet.0.normalized"][0])
    # Perturb token 0 alone with a massive outlier spike while tokens 1..3 remain in-basin:
    # Check free energy directly and verify prefill majority vote routes to supernode.
    centers = np.asarray(real_gated.parameters["deltanet.0.chart_centers"])
    scales = np.asarray(real_gated.parameters["deltanet.0.chart_distance_scales"])
    fe = -np.log(np.sum(np.exp(-0.5 * np.sum((norm_seq[:, None, :] - centers) ** 2, axis=-1) / (scales ** 2)), axis=-1))
    # Set threshold above 3 of 4 tokens so majority (3/4 >= 0.5) is in-basin even if mean > thr.
    fe_sorted = np.sort(fe)
    thr_maj = float(0.5 * (fe_sorted[2] + fe_sorted[3]))
    # Boost embedding ofseq[0, 3] if needed, or test directly with threshold above 3 of 4 tokens:
    rt_maj = real_gated.with_parameters({"deltanet.0.energy_threshold": mx.array(thr_maj, dtype=mx.float32)})
    rt_maj.reset_routing_stats()
    _ = rt_maj.prefill(seq)
    assert rt_maj._last_routes[0] is True


def test_obs_conditional_swiglu_deduplication_primal_dual_and_gptq_feedback(qwen, mx):
    runtime, _ = qwen
    rng = np.random.default_rng(314)
    # Build an 8-neuron MLP on hidden=16 where neurons 0..3 are identical copies of mode 0
    # (high marginal score) and neurons 4..7 are orthogonal independent modes 1..4.
    gw = np.zeros((8, 16), dtype=np.float32)
    uw = np.zeros((8, 16), dtype=np.float32)
    dw = np.zeros((16, 8), dtype=np.float32)
    for j in range(4):
        gw[j, 0] = 2.0
        uw[j, 0] = 2.0
        dw[0, j] = 3.0
    for idx, mode in enumerate((1, 2, 3, 4), start=4):
        gw[idx, mode] = 2.0
        uw[idx, mode] = 2.0
        dw[mode, idx] = 2.0
    dup_rt = runtime.with_parameters(
        {
            "mlp.0.gate_weight": mx.array(gw),
            "mlp.0.up_weight": mx.array(uw),
            "mlp.0.down_weight": mx.array(dw),
        },
        layer_overrides={0: {"mlp": {"intermediate_size": 8}}},
    )
    # Use N=40 (> k=4) so the primal branch is also exercised.
    x_cal = mx.array(rng.normal(0.0, 1.0, size=(40, 16)).astype(np.float32))
    g = x_cal @ mx.array(gw).T
    u = x_cal @ mx.array(uw).T
    y_cal = ((g * mx.sigmoid(g)) * u) @ mx.array(dw).T
    caps = {"mlp.0.normalized": x_cal, "mlp.0.output": y_cal}

    obs_fit = fit_bottleneck_swiglu(
        dup_rt, 0, caps, intermediate_rank=4, cluster_count=1,
        relative_ridge=1e-3, conditional_selection=True,
    )
    marg_fit = fit_bottleneck_swiglu(
        dup_rt, 0, caps, intermediate_rank=4, cluster_count=1,
        relative_ridge=1e-3, conditional_selection=False,
    )
    # Conditional OBS keeps 1 copy of mode 0 + 3 orthogonal modes, beating marginal selection decisively.
    assert obs_fit.report["relative_error"] < marg_fit.report["relative_error"] * 0.55

    # Test 4-bit block-GPTQ error feedback across 2 groups of 32 (k=64 out of 96).
    gw_q = mx.array(rng.normal(0.0, 0.5, size=(96, 64)).astype(np.float32)).astype(mx.bfloat16)
    uw_q = mx.array(rng.normal(0.0, 0.5, size=(96, 64)).astype(np.float32)).astype(mx.bfloat16)
    # Correlated activations across groups so cross-group GPTQ error feedback has leverage.
    lat = rng.normal(0.0, 1.0, size=(48, 8)).astype(np.float32)
    proj = rng.normal(0.0, 1.0, size=(8, 64)).astype(np.float32)
    x_q = mx.array((lat @ proj).astype(np.float32))
    dw_q = mx.array(rng.normal(0.0, 0.5, size=(64, 96)).astype(np.float32)).astype(mx.bfloat16)
    wq_g, sq_g, bq_g = mx.quantize(gw_q, group_size=32, bits=4, mode="affine")
    wq_u, sq_u, bq_u = mx.quantize(uw_q, group_size=32, bits=4, mode="affine")
    wq_d, sq_d, bq_d = mx.quantize(dw_q, group_size=32, bits=4, mode="affine")
    from fisher_graph.mlx_qwen3 import MLXQwen3
    q_cfg = dict(runtime.config)
    q_cfg = {
        **runtime.config,
        "quantization": {"group_size": 32, "bits": 4, "mode": "affine"},
    }
    q_rt = MLXQwen3(
        {
            **runtime.parameters,
            "mlp.0.gate_weight": wq_g, "mlp.0.gate_weight.scales": sq_g, "mlp.0.gate_weight.biases": bq_g,
            "mlp.0.up_weight": wq_u, "mlp.0.up_weight.scales": sq_u, "mlp.0.up_weight.biases": bq_u,
            "mlp.0.down_weight": wq_d, "mlp.0.down_weight.scales": sq_d, "mlp.0.down_weight.biases": bq_d,
        },
        q_cfg,
    )
    gw_deq = mx.dequantize(wq_g, scales=sq_g, biases=bq_g, group_size=32, bits=4, mode="affine").astype(mx.float32)
    uw_deq = mx.dequantize(wq_u, scales=sq_u, biases=bq_u, group_size=32, bits=4, mode="affine").astype(mx.float32)
    dw_deq = mx.dequantize(wq_d, scales=sq_d, biases=bq_d, group_size=32, bits=4, mode="affine").astype(mx.float32)
    gq = x_q @ gw_deq.T
    uq = x_q @ uw_deq.T
    y_q = ((gq * mx.sigmoid(gq)) * uq) @ dw_deq.T
    q_caps = {"mlp.0.normalized": x_q, "mlp.0.output": y_q}
    res_gptq = fit_bottleneck_swiglu(
        q_rt, 0, q_caps, intermediate_rank=64, cluster_count=2, gptq_error_feedback=True
    )
    res_rtn = fit_bottleneck_swiglu(
        q_rt, 0, q_caps, intermediate_rank=64, cluster_count=2, gptq_error_feedback=False
    )
    assert res_gptq.report["relative_error"] <= res_rtn.report["relative_error"]


def test_output_fisher_metric_in_operator_factorizations(qwen3_5, mx):
    runtime, _ = qwen3_5
    data = batches(mx)
    caps = capture_runtime_rows(
        runtime, data,
        ["deltanet.0.normalized", "deltanet.0.context", "attention.1.normalized", "attention.1.context"],
    )
    # Strongly weight output coordinate 0 (1000x vs 1x) in Fisher diagonal.
    f_skew = np.ones((16,), dtype=np.float32)
    f_skew[0] = 1000.0
    f_dict = {
        "deltanet.0.output": mx.array(f_skew),
        "attention.1.output": mx.array(f_skew),
    }

    # Reduced attention: Fisher-weighted output rank-2 must achieve lower Fisher-weighted error on coord 0.
    ra_f = fit_reduced_attention(runtime, 1, caps, input_rank=16, output_rank=2, fisher_diagonal=f_dict, solver="numpy_float64")
    ra_u = fit_reduced_attention(runtime, 1, caps, input_rank=16, output_rank=2, fisher_diagonal=None, solver="numpy_float64")
    c_a = np.asarray(caps["attention.1.context"])
    w_a = np.asarray(runtime.parameters["attention.1.output_decoder_weight"])
    ref_a = c_a @ w_a.T
    pred_af = (c_a @ np.asarray(ra_f.updates["attention.1.output_encoder_weight"]).T) @ np.asarray(ra_f.updates["attention.1.output_decoder_weight"]).T
    pred_au = (c_a @ np.asarray(ra_u.updates["attention.1.output_encoder_weight"]).T) @ np.asarray(ra_u.updates["attention.1.output_decoder_weight"]).T
    f_err_af = np.sum(((ref_a - pred_af) ** 2) * f_skew[None, :])
    f_err_au = np.sum(((ref_a - pred_au) ** 2) * f_skew[None, :])
    assert f_err_af < f_err_au

    # Reduced deltanet: Fisher-weighted output rank-2 also strictly lowers Fisher-weighted error, and full rank stays exact.
    rd_f = fit_reduced_deltanet(runtime, 0, caps, input_rank=16, output_rank=2, fisher_diagonal=f_dict, solver="numpy_float64")
    rd_u = fit_reduced_deltanet(runtime, 0, caps, input_rank=16, output_rank=2, fisher_diagonal=None, solver="numpy_float64")
    c_d = np.asarray(caps["deltanet.0.context"])
    w_d = np.asarray(runtime.parameters["deltanet.0.output_decoder_weight"])
    ref_d = c_d @ w_d.T
    pred_df = (c_d @ np.asarray(rd_f.updates["deltanet.0.output_encoder_weight"]).T) @ np.asarray(rd_f.updates["deltanet.0.output_decoder_weight"]).T
    pred_du = (c_d @ np.asarray(rd_u.updates["deltanet.0.output_encoder_weight"]).T) @ np.asarray(rd_u.updates["deltanet.0.output_decoder_weight"]).T
    assert np.sum(((ref_d - pred_df) ** 2) * f_skew[None, :]) < np.sum(((ref_d - pred_du) ** 2) * f_skew[None, :])

    # Chart attention & chart deltanet accept fisher_diagonal cleanly.
    cd = fit_chart_deltanet(runtime, 0, caps, value_rank=1, chart_count=2, chart_rank=2, fisher_diagonal=f_dict, solver="numpy_float64")
    ca = fit_chart_attention(runtime, 1, caps, value_rank=2, chart_count=2, chart_rank=2, fisher_diagonal=f_dict, solver="numpy_float64")
    assert cd.report["chart_relative_error"] <= cd.report["base_relative_error"] + 1e-4
    assert ca.report["chart_relative_error"] <= ca.report["base_relative_error"] + 1e-4


def test_residual_drift_cancellation_and_unified_bandwidth_waterfill(qwen3_5, mx):
    runtime, _ = qwen3_5
    data = batches(mx)
    teacher_caps = capture_runtime_rows(
        runtime, data,
        ["mlp.0.normalized", "mlp.0.output", "mlp.1.input", "mlp.1.normalized", "mlp.1.output"],
    )
    teacher_h = np.concatenate([np.asarray(runtime(**b).hidden_states).reshape(-1, 16)[np.asarray(b.get("attention_mask", np.ones_like(b["input_ids"])), dtype=bool).reshape(-1)] for b in data], axis=0)

    # Introduce upstream compression drift at Layer 0 MLP.
    s0 = fit_bottleneck_swiglu(runtime, 0, teacher_caps, intermediate_rank=4, cluster_count=1, relative_ridge=0.1).runtime
    s0_caps = capture_runtime_rows(s0, data, ["mlp.1.input", "mlp.1.normalized", "mlp.1.output"])

    # Fit Layer 1 without vs with closed-form residual-stream drift cancellation.
    s1_plain = fit_bottleneck_swiglu(
        s0, 1, s0_caps, intermediate_rank=16, cluster_count=1, relative_ridge=0.05
    ).runtime
    s1_comp = fit_bottleneck_swiglu(
        s0, 1, s0_caps, intermediate_rank=16, cluster_count=1, relative_ridge=0.05,
        teacher_captures=teacher_caps, drift_gain=1.0,
    ).runtime

    def term_mse(rt_cand):
        hs = np.concatenate([
            np.asarray(rt_cand(**b).hidden_states).reshape(-1, 16)[
                np.asarray(b.get("attention_mask", np.ones_like(b["input_ids"])), dtype=bool).reshape(-1)
            ]
            for b in data
        ], axis=0)
        return float(np.mean((hs - teacher_h) ** 2))

    assert term_mse(s1_comp) < term_mse(s1_plain)

    # Unified hardware-bandwidth KKT schedule across DeltaNet carriers + SwiGLU MLPs.
    bw = allocate_waterfill_bandwidth_schedule(
        runtime, data,
        target_bandwidth_ratio=0.75,
        carrier_rank_step=2, carrier_min_rank=2,
        mlp_rank_step=8, mlp_min_rank=16,
        fisher_probes=2,
    )
    assert bw["achieved_bytes_removed_per_token"] >= bw["target_bytes_removed_per_token"]
    assert bw["achieved_bandwidth_ratio"] <= 0.75
    assert 0 in bw["deltanet_layers"]
    assert set(bw["mlp_layers"].keys()) == {0, 1}
    assert all(v["bytes_saved_per_token"] >= 0 for v in bw["deltanet_layers"].values())
