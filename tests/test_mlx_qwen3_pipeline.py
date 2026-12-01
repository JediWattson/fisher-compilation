"""Local CLI validation, including a tiny real Qwen conversion/fit/decode."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from fisher_graph.mlx_qwen3_pipeline import _layers, _read_corpus, main


def test_help_does_not_load_mlx():
    result = subprocess.run(
        [sys.executable, "-c", "import sys; from fisher_graph.mlx_qwen3_pipeline import build_parser; "
         "build_parser().format_help(); assert 'mlx.core' not in sys.modules"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr


def test_layer_selection():
    assert _layers("0,2,4-6,2", 8) == (0, 2, 4, 5, 6)
    assert _layers("all", 3) == (0, 1, 2)
    for value in ("", "2-0", "-1", "0,8", "1-2-3"):
        with pytest.raises(ValueError):
            _layers(value, 8)


def test_corpus_bounds_and_explicit_positions(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps({
        "input_ids": [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]],
        "attention_mask": [[0, 1, 1, 1, 1], [1, 1, 1, 1, 1]],
        "position_ids": [[0, 2, 4, 6, 8], [1, 3, 5, 7, 9]],
    }) + "\n")
    batches = _read_corpus(path, max_examples=2, max_length=4, max_tokens=7)
    assert batches == [
        {"input_ids": [[0, 1, 2, 3]], "attention_mask": [[0, 1, 1, 1]], "position_ids": [[0, 2, 4, 6]]},
        {"input_ids": [[5, 6, 7]], "attention_mask": [[1, 1, 1]], "position_ids": [[1, 3, 5]]},
    ]
    assert len(_read_corpus(path, max_examples=1)) == 1
    with pytest.raises(ValueError, match="at least two"):
        _read_corpus(path, max_tokens=1)
    with pytest.raises(ValueError, match="outside.*vocabulary"):
        _read_corpus(path, vocab_size=3)


@pytest.mark.parametrize("item,match", [
    ({"text": "example"}, "requires --tokenizer"),
    ({"input_ids": [1, -1]}, "nonnegative integers"),
    ({"input_ids": [1, 2], "attention_mask": [1]}, "align"),
    ({"input_ids": [1, 2], "attention_mask": [1, 2]}, "binary"),
    ({"input_ids": [1, 2], "position_ids": [0, -1]}, "nonnegative integers"),
    ({"input_ids": [1, 2], "attention_mask": [0, 1]}, "at least two"),
])
def test_invalid_corpus(tmp_path, item, match):
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps(item) + "\n")
    with pytest.raises(ValueError, match=match):
        _read_corpus(path)


def test_real_local_convert_fit_and_generate(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MLX_ENABLE_TF32", "0")
    from fisher_graph.mlx_executor import mlx_metal_is_usable
    if not mlx_metal_is_usable():
        pytest.skip("MLX/Metal is unavailable")
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    from fisher_graph.mlx_qwen3 import MLXQwen3

    source = tmp_path / "hf"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(731)
        config = transformers.Qwen3Config(
            vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, head_dim=4, max_position_embeddings=64,
            tie_word_embeddings=True, attention_dropout=0.0,
            pad_token_id=0, eos_token_id=2,
        )
        model = transformers.Qwen3ForCausalLM(config).eval()
    model.save_pretrained(source, safe_serialization=True)
    del model
    vocab = {"[PAD]": 0, "[UNK]": 1, "[EOS]": 2, **{f"word{i}": i for i in range(3, 32)}}
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]", eos_token="[EOS]",
    )
    tokenizer.save_pretrained(source)
    original = tmp_path / "exact"
    fitted = tmp_path / "fitted"
    assert main(["convert", "--hf-snapshot", str(source), "--tokenizer", str(source),
                 "--output", str(original)]) == 0
    corpus = tmp_path / "calibration.jsonl"
    corpus.write_text("\n".join(json.dumps({"input_ids": list(range(i, i + 8))}) for i in range(3, 7)) + "\n")
    assert main([
        "fit", "--artifact", str(original), "--corpus", str(corpus), "--layers", "0",
        "--attention-input-rank", "8", "--attention-output-rank", "6", "--chart-count", "2",
        "--chart-rank", "4", "--generator-rank", "4", "--trajectory-steps", "2",
        "--output", str(fitted),
    ]) == 0
    report = json.loads((fitted / "pipeline_report.json").read_text())
    assert report["calibration_examples"] == 4
    assert report["calibration_physical_tokens"] == 32
    assert report["mlx_enable_tf32"] == "0"
    assert report["heldout_confirmation"] is False
    assert len(report["fits"]) == 2
    assert report["trajectory"] is not None
    runtime = MLXQwen3.load(fitted)
    assert runtime.parameters["attention.0.input_basis"].shape == (16, 8)
    assert "mlp.0.gate_weight" not in runtime.parameters
    assert "mlp.1.gate_weight" in runtime.parameters
    assert "attention.0.input_basis" not in MLXQwen3.load(original).parameters
    completion = tmp_path / "results" / "completion.json"
    capsys.readouterr()
    assert main([
        "generate", "--artifact", str(fitted), "--tokenizer", str(source),
        "--prompt", "word3 word4", "--max-new-tokens", "3", "--ignore-eos", "--report", str(completion),
    ]) == 0
    generated = json.loads(completion.read_text())
    assert generated["prompt_tokens"] == 2
    assert len(generated["generated_token_ids"]) == 3
    assert generated["decoding"] == "greedy"
    assert generated["completion"] == capsys.readouterr().out.strip()
    xray_report = tmp_path / "results" / "xray.json"
    assert main([
        "xray", "--artifact", str(fitted), "--tokenizer", str(source),
        "--prompt", "word3 word4", "--report", str(xray_report),
    ]) == 0
    xray_data = json.loads(xray_report.read_text())
    assert xray_data["operation"] == "xray"
    assert xray_data["reduced_attention_layers"] == [0]
    assert xray_data["chart_mlp_layers"] == [0]
    assert len(xray_data["top5_predictions"]) == 5
    assert len(xray_data["ablation_impacts"]) == 2
    capsys.readouterr()
    assert main([
        "interactive", "--artifact", str(fitted), "--reference-artifact", str(original),
        "--tokenizer", str(source), "--prompt", "word3 word4", "--max-new-tokens", "2",
        "--ignore-eos", "--mute-attn-layer", "0", "--mute-chart", "0:1", "--debug",
    ]) == 0
    interactive_out = capsys.readouterr().out
    assert "[compiled]" in interactive_out
    assert "[exact]" in interactive_out
    assert "[mutes]" in interactive_out
    assert main([
        "interactive", "--artifact", str(fitted), "--tokenizer", str(source),
        "--prompt", "word3 word4", "--max-new-tokens", "2", "--ignore-eos",
    ]) == 0
    clean_out = capsys.readouterr().out
    assert "[compiled]" not in clean_out and "[top-5]" not in clean_out
    assert os.environ["MLX_ENABLE_TF32"] == "0"


def test_speculative_decode_parity(tmp_path, monkeypatch):
    """N-gram speculative decode must commit exactly the tokens the baseline
    greedy loop produces, on a real fitted artifact (verify + KV rollback)."""
    monkeypatch.setenv("MLX_ENABLE_TF32", "0")
    from fisher_graph.mlx_executor import mlx_metal_is_usable
    if not mlx_metal_is_usable():
        pytest.skip("MLX/Metal is unavailable")
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    import mlx.core as mx

    from fisher_graph.mlx_qwen3 import MLXQwen3
    from fisher_graph.mlx_qwen3_pipeline import (
        _dense_cache,
        _greedy_continuation,
        _ngram_draft,
        _rollback_cache,
    )

    assert _ngram_draft([3, 4, 3, 4, 3], 8) == [4, 3]
    assert _ngram_draft([1, 2, 3, 1, 2, 4], 4) == []
    assert _ngram_draft([1, 2, 3, 4, 5], 4) == []
    assert _ngram_draft([9], 4) == []

    source = tmp_path / "hf"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(731)
        config = transformers.Qwen3Config(
            vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, head_dim=4, max_position_embeddings=64,
            tie_word_embeddings=True, attention_dropout=0.0,
            pad_token_id=0, eos_token_id=2,
        )
        model = transformers.Qwen3ForCausalLM(config).eval()
    model.save_pretrained(source, safe_serialization=True)
    del model
    vocab = {"[PAD]": 0, "[UNK]": 1, "[EOS]": 2, **{f"word{i}": i for i in range(3, 32)}}
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]", eos_token="[EOS]",
    )
    tokenizer.save_pretrained(source)
    fitted = tmp_path / "fitted"
    assert main(["convert", "--hf-snapshot", str(source), "--tokenizer", str(source),
                 "--output", str(fitted)]) == 0

    spec_rt = MLXQwen3.load(fitted)
    base_rt = MLXQwen3.load(fitted)
    prompt_ids = tokenizer("word3 word4 word3 word4", add_special_tokens=True).input_ids
    _, spec_ids, _, _ = _greedy_continuation(
        spec_rt, tokenizer, prompt_ids, max_new_tokens=8, ignore_eos=True, spec_draft=8)
    _, base_ids, _, _ = _greedy_continuation(
        base_rt, tokenizer, prompt_ids, max_new_tokens=8, ignore_eos=True)
    assert spec_ids == base_ids
    stats = spec_rt.spec_stats
    assert stats["rounds"] + stats["fallback"] >= 1
    assert stats["accepted"] <= stats["proposed"]

    # Rollback/dense-cache helpers on a real verify pass.
    out = base_rt.prefill(mx.array([prompt_ids], dtype=mx.int32))
    verify = base_rt(mx.array([[7, 8, 9]], dtype=mx.int32), cache=out.cache,
                     capture_kv_states=True)
    keep = out.cache.length + 2
    rolled = _rollback_cache(verify, keep, 1)
    assert rolled.attention_mask.shape[1] == keep
    assert rolled.position_ids.shape[1] == keep
    for kv in rolled.key_values:
        if kv is not None and kv[0] is not None and kv[0].ndim == 4:
            assert kv[0].shape[2] == keep and kv[1].shape[2] == keep
    assert _dense_cache(rolled) is rolled

    padded = base_rt._pad_cache(out.cache, 32)
    assert padded.fixed_capacity is True
    assert padded.length == out.cache.length
    dense = _dense_cache(padded)
    assert dense.fixed_capacity is False
    assert dense.attention_mask.shape[1] == out.cache.length


def _tiny_qwen3_5_hybrid(seed=512, key_head_dim=32):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    from fisher_graph.mlx_qwen3 import MLXQwen3

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        config = transformers.Qwen3_5TextConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, partial_rotary_factor=0.5,
            linear_num_key_heads=2, linear_num_value_heads=4,
            linear_key_head_dim=key_head_dim, linear_value_head_dim=4,
            linear_conv_kernel_dim=4, full_attention_interval=2,
            max_position_embeddings=512, tie_word_embeddings=True,
            attention_dropout=0.0,
        )
        config._attn_implementation = "eager"
        model = transformers.Qwen3_5ForCausalLM(config).eval().requires_grad_(False)
    runtime = MLXQwen3.from_hf(model)
    vocab = {"[PAD]": 0, "[UNK]": 1, "[EOS]": 2, **{f"word{i}": i for i in range(3, 32)}}
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]", eos_token="[EOS]",
    )
    return runtime, tokenizer


def test_compiled_decode_hidden_states_capacity_bucketing_and_fallback(monkeypatch):
    monkeypatch.setenv("MLX_ENABLE_TF32", "0")
    from fisher_graph.mlx_executor import mlx_metal_is_usable
    if not mlx_metal_is_usable():
        pytest.skip("MLX/Metal is unavailable")
    import mlx.core as mx
    import numpy as np
    from fisher_graph.mlx_qwen3 import _next_capacity

    assert _next_capacity(10) == 256
    assert _next_capacity(140) == 256
    assert _next_capacity(253) == 256
    assert _next_capacity(254) == 512
    assert _next_capacity(260) == 512

    rt, _ = _tiny_qwen3_5_hybrid(seed=611)
    eager_rt, _ = _tiny_qwen3_5_hybrid(seed=611)

    prompt = mx.array([[3, 4, 5, 6]], dtype=mx.int32)
    out = rt.prefill(prompt)
    e_out = eager_rt.prefill(prompt)
    for step_idx, tok in enumerate((7, 8, 9, 10)):
        tok_arr = mx.array([[tok]], dtype=mx.int32)
        out = rt.decode(tok_arr, out.cache)
        e_out = eager_rt(tok_arr, cache=e_out.cache)
        assert out.cache.length == 4 + step_idx + 1
        np.testing.assert_allclose(np.asarray(out.logits), np.asarray(e_out.logits), rtol=2e-4, atol=2e-4)
        np.testing.assert_allclose(
            np.asarray(out.hidden_states), np.asarray(e_out.hidden_states), rtol=2e-4, atol=2e-4
        )
        assert out.hidden_states.shape == e_out.hidden_states.shape
    assert out.cache.fixed_capacity is True
    assert out.cache.attention_mask.shape[1] == 256

    # Exception in compiled step must restore orig_cache and match eager decode without RoPE corruption.
    fail_rt, _ = _tiny_qwen3_5_hybrid(seed=611)
    f_out = fail_rt.prefill(prompt)
    f_out = fail_rt.decode(mx.array([[7]], dtype=mx.int32), f_out.cache)  # warm _fast_cache
    assert () in fail_rt._warmed_routes

    def boom(*args, **kwargs):
        raise RuntimeError("simulated compile failure")

    monkeypatch.setattr(fail_rt, "_ensure_decode_step", lambda: boom)
    e2 = eager_rt.prefill(prompt)
    e2 = eager_rt(mx.array([[7]], dtype=mx.int32), cache=e2.cache)
    f_out = fail_rt.decode(mx.array([[8]], dtype=mx.int32), f_out.cache)
    e2 = eager_rt(mx.array([[8]], dtype=mx.int32), cache=e2.cache)
    assert fail_rt._decode_step_failed is True
    assert f_out.cache.fixed_capacity is False
    np.testing.assert_allclose(np.asarray(f_out.logits), np.asarray(e2.logits), rtol=2e-4, atol=2e-4)


def test_multiturn_energy_gate_routes_unfreeze_and_per_tok_super_conv_parity(monkeypatch):
    monkeypatch.setenv("MLX_ENABLE_TF32", "0")
    from fisher_graph.mlx_executor import mlx_metal_is_usable
    if not mlx_metal_is_usable():
        pytest.skip("MLX/Metal is unavailable")
    import mlx.core as mx
    import numpy as np
    from fisher_graph.mlx_qwen3_fit import capture_runtime_rows, fit_coalesced_deltanet
    from fisher_graph.mlx_qwen3_pipeline import _rollback_cache

    base_rt, _ = _tiny_qwen3_5_hybrid(seed=713, key_head_dim=8)
    cal_batches = [
        {"input_ids": mx.array([[3, 4, 5, 6, 7, 8]], dtype=mx.int32)},
        {"input_ids": mx.array([[9, 10, 11, 12, 13, 14]], dtype=mx.int32)},
    ]
    coal_rows = capture_runtime_rows(
        base_rt, cal_batches, ["deltanet.0.normalized", "deltanet.0.delta", "mlp.0.delta"]
    )
    dyn = fit_coalesced_deltanet(
        base_rt, 0, coal_rows, coalesce_mlp=True, energy_skip_quantile=0.5,
        transport_rank=4, chart_count=2, chart_rank=2, solver="numpy_float64",
    ).runtime

    # Measure per-token free energy at layer 0 to pick guaranteed in-basin vs out-of-basin tokens.
    all_toks = mx.array([list(range(3, 25))], dtype=mx.int32)
    caps = dyn(all_toks, capture=["deltanet.0.normalized"]).captures["deltanet.0.normalized"][0]
    centers = dyn.parameters["deltanet.0.chart_centers"]
    scales = dyn.parameters["deltanet.0.chart_distance_scales"]
    temp = dyn.layers[0]["deltanet"].get("temperature", 1.0)
    fe = np.asarray(-mx.logsumexp(-0.5 * mx.sum((caps[:, None, :] - centers) ** 2, axis=-1) / (scales ** 2 * temp), axis=-1))
    in_tok = int(3 + np.argmin(fe))
    out_tok = int(3 + np.argmax(fe))
    mid_thr = float(0.5 * (fe.min() + fe.max()))
    dyn = dyn.with_parameters({"deltanet.0.energy_threshold": mx.array(mid_thr, dtype=mx.float32)})

    # 1. Multi-turn prefill must unfreeze routes and select distinct compiled decode graphs.
    p_in = mx.array([[in_tok, in_tok]], dtype=mx.int32)
    p_out = mx.array([[out_tok, out_tok]], dtype=mx.int32)
    dyn.reset_routing_stats()
    o1 = dyn.prefill(p_in)
    o1 = dyn.decode(mx.array([[in_tok]], dtype=mx.int32), o1.cache)  # warm
    o1 = dyn.decode(mx.array([[in_tok]], dtype=mx.int32), o1.cache)  # compiled with {0: True}
    assert dyn._frozen_routes == {0: True}
    assert ((0, True),) in dyn._decode_steps

    # Turn 2 with out-of-basin prompt must NOT remain stuck on {0: True}.
    o2 = dyn.prefill(p_out)
    assert dyn._frozen_routes is None
    o2 = dyn.decode(mx.array([[out_tok]], dtype=mx.int32), o2.cache)  # warm {0: False}
    o2 = dyn.decode(mx.array([[out_tok]], dtype=mx.int32), o2.cache)  # compiled with {0: False}
    assert dyn._frozen_routes == {0: False}
    assert ((0, False),) in dyn._decode_steps
    assert len(dyn._decode_steps) == 2

    # Turn 3 back to in-basin prompt reuses the existing compiled graph immediately.
    o3 = dyn.prefill(p_in)
    o3 = dyn.decode(mx.array([[in_tok]], dtype=mx.int32), o3.cache)
    assert dyn._frozen_routes == {0: True}
    assert o3.cache.fixed_capacity is True
    assert len(dyn._decode_steps) == 2

    # 2. per_tok_super under capture_kv_states=True must match sequential t=1 conv/rec/output semantics.
    dyn.reset_routing_stats()
    prefix = mx.array([[out_tok, out_tok]], dtype=mx.int32)
    seq_out = dyn.prefill(prefix)
    mixed = [out_tok, in_tok, out_tok, in_tok, out_tok]

    # Sequential t=1 reference (eager, unfrozen dynamic gate).
    seq_logits = []
    seq_caches = []
    cur_cache = seq_out.cache
    for tok in mixed:
        step_out = dyn(mx.array([[tok]], dtype=mx.int32), cache=cur_cache)
        seq_logits.append(np.asarray(step_out.logits[0, 0]))
        seq_caches.append(step_out.cache)
        cur_cache = step_out.cache

    # Single multi-token verify pass with capture_kv_states=True (unfrozen -> per_tok_super).
    dyn._frozen_routes = None
    verify = dyn(mx.array([mixed], dtype=mx.int32), cache=seq_out.cache, capture_kv_states=True)
    v_logits = np.asarray(verify.logits[0])
    for idx in range(len(mixed)):
        np.testing.assert_allclose(v_logits[idx], seq_logits[idx], rtol=2e-4, atol=2e-4)
        rolled = _rollback_cache(verify, seq_out.cache.length + idx + 1, idx)
        np.testing.assert_allclose(
            np.asarray(rolled.key_values[0][0]), np.asarray(seq_caches[idx].key_values[0][0]),
            rtol=2e-4, atol=2e-4,
        )
        np.testing.assert_allclose(
            np.asarray(rolled.key_values[0][1]), np.asarray(seq_caches[idx].key_values[0][1]),
            rtol=2e-4, atol=2e-4,
        )
        # Continue one step after rollback and verify exact parity.
        cont_v = dyn(mx.array([[out_tok]], dtype=mx.int32), cache=rolled)
        cont_s = dyn(mx.array([[out_tok]], dtype=mx.int32), cache=seq_caches[idx])
        np.testing.assert_allclose(
            np.asarray(cont_v.logits), np.asarray(cont_s.logits), rtol=2e-4, atol=2e-4
        )


def test_deltanet_speculative_decode_parity_bounds_and_sampling(monkeypatch):
    monkeypatch.setenv("MLX_ENABLE_TF32", "0")
    from fisher_graph.mlx_executor import mlx_metal_is_usable
    if not mlx_metal_is_usable():
        pytest.skip("MLX/Metal is unavailable")
    import numpy as np
    from fisher_graph.mlx_qwen3_pipeline import _greedy_continuation

    spec_rt, tokenizer = _tiny_qwen3_5_hybrid(seed=823, key_head_dim=32)
    base_rt, _ = _tiny_qwen3_5_hybrid(seed=823, key_head_dim=32)
    prompt_ids = tokenizer("word3 word4 word3 word4 word5 word3 word4", add_special_tokens=True).input_ids

    # 1. Greedy parity on hybrid DeltaNet (fused Metal kernel) + Attention.
    emitted_chunks = []
    text_s, spec_ids, _, _ = _greedy_continuation(
        spec_rt, tokenizer, prompt_ids, max_new_tokens=10, ignore_eos=True,
        spec_draft=4, emit=emitted_chunks.append,
    )
    text_b, base_ids, _, _ = _greedy_continuation(
        base_rt, tokenizer, prompt_ids, max_new_tokens=10, ignore_eos=True,
    )
    assert spec_ids == base_ids
    assert len(spec_ids) == 10
    assert "".join(emitted_chunks) == text_s == text_b
    assert spec_rt.spec_stats["rounds"] >= 1
    assert base_rt.spec_stats is None

    # 2. max_new_tokens=1 must not run any wasted decode/verify passes.
    decode_calls = []
    orig_decode = spec_rt.decode
    monkeypatch.setattr(spec_rt, "decode", lambda *a, **kw: (decode_calls.append(1), orig_decode(*a, **kw))[1])
    _, one_ids, _, _ = _greedy_continuation(
        spec_rt, tokenizer, prompt_ids, max_new_tokens=1, ignore_eos=True, spec_draft=4
    )
    assert len(one_ids) == 1
    assert decode_calls == []
    assert spec_rt.spec_stats == {"rounds": 0, "proposed": 0, "accepted": 0, "fallback": 0}
    monkeypatch.setattr(spec_rt, "decode", orig_decode)

    # 3. Sampling mode (temperature > 0) must actually execute speculative verify rounds.
    np.random.seed(1234)
    # Include [anchor, v, anchor] for all vocab ids so [samp_prompt[-1], pending] always matches a 2-gram.
    anchor = prompt_ids[-1]
    samp_prompt = [x for v in range(3, 32) for x in (anchor, v)] + [anchor]
    emitted_samp = []
    text_samp, samp_ids, _, _ = _greedy_continuation(
        spec_rt, tokenizer, samp_prompt, max_new_tokens=10, ignore_eos=True,
        temperature=0.7, top_p=0.9, repetition_penalty=1.15,
        spec_draft=4, emit=emitted_samp.append,
    )
    assert len(samp_ids) == 10
    assert "".join(emitted_samp) == text_samp
    assert spec_rt.spec_stats is not None
    assert spec_rt.spec_stats["rounds"] >= 1
    assert spec_rt.spec_stats["proposed"] >= 1

    # 4. Subsequent non-spec run clears stale spec_stats.
    _, _, _, _ = _greedy_continuation(
        spec_rt, tokenizer, prompt_ids, max_new_tokens=3, ignore_eos=True, spec_draft=0
    )
    assert spec_rt.spec_stats is None

    # 5. Metal GDN snapshot kernel + compiled fixed-capacity verify & zero-copy rollback parity.
    import mlx.core as mx
    from fisher_graph.mlx_qwen3_pipeline import _rollback_cache

    v_rt, _ = _tiny_qwen3_5_hybrid(seed=823, key_head_dim=32)
    ref_rt, _ = _tiny_qwen3_5_hybrid(seed=823, key_head_dim=32)
    p_arr = mx.array([prompt_ids], dtype=mx.int32)
    o_v = v_rt.prefill(p_arr)
    o_r = ref_rt.prefill(p_arr)
    # Warm verify once, then run compiled fixed-capacity verify on 5 tokens.
    o_v = v_rt.verify(mx.array([[5, 6]], dtype=mx.int32), o_v.cache)
    o_v = _rollback_cache(o_v, len(prompt_ids), 0)
    # Re-prefill cleanly so cache starts at prompt_ids with _verify_steps warmed.
    o_v = v_rt.prefill(p_arr)
    cands = [5, 6, 7, 8, 9]
    ver = v_rt.verify(mx.array([cands], dtype=mx.int32), o_v.cache)
    assert v_rt._verify_step_failed is False
    assert ver.cache.fixed_capacity is True
    assert ver.cache.length == len(prompt_ids) + len(cands)
    assert ver.kv_states[0][0].shape[0] == len(cands)
    assert ver.kv_states[0][1].shape[0] == len(cands)

    # Sequential eager reference for every prefix 0..len(cands)-1.
    cur_r = o_r.cache
    for idx, tok in enumerate(cands):
        step_r = ref_rt(mx.array([[tok]], dtype=mx.int32), cache=cur_r)
        cur_r = step_r.cache
        np.testing.assert_allclose(
            np.asarray(ver.logits[0, idx]), np.asarray(step_r.logits[0, 0]), rtol=2e-4, atol=2e-4
        )
        rolled = _rollback_cache(ver, len(prompt_ids) + idx + 1, idx)
        assert rolled.fixed_capacity is True
        assert rolled.length == len(prompt_ids) + idx + 1
        # Continue with compiled decode on the zero-copy rolled-back fixed-capacity cache!
        cont_v = v_rt.decode(mx.array([[10]], dtype=mx.int32), rolled)
        cont_r = ref_rt(mx.array([[10]], dtype=mx.int32), cache=cur_r)
        np.testing.assert_allclose(
            np.asarray(cont_v.logits), np.asarray(cont_r.logits), rtol=2e-4, atol=2e-4
        )


def test_gpu_sampling_pipeline_top_p_rep_penalty_and_seed_determinism(monkeypatch):
    monkeypatch.setenv("MLX_ENABLE_TF32", "0")
    from fisher_graph.mlx_executor import mlx_metal_is_usable
    if not mlx_metal_is_usable():
        pytest.skip("MLX/Metal is unavailable")
    import mlx.core as mx
    import numpy as np
    from fisher_graph.mlx_qwen3_pipeline import _gpu_sample_token, _greedy_continuation

    # 1. Exact top-p support cutoff + repetition penalty on GPU.
    logits = mx.array([[[-10.0, 4.0, 3.8, -10.0, 0.5]]], dtype=mx.float32)
    seen = mx.array([False, True, False, False, False], dtype=mx.bool_)
    np.random.seed(77)
    draws = [
        int(_gpu_sample_token(logits, seen, temperature=1.0, top_p=0.65, repetition_penalty=4.0).item())
        for _ in range(32)
    ]
    # Token 1 (logit 4.0 -> 1.0 after rep_pen=4.0) is pushed well below token 2 (logit 3.8, prob ~0.92 > top_p=0.65).
    assert set(draws) == {2}

    # 2. Seed determinism + pipelined sampling generation.
    rt, tokenizer = _tiny_qwen3_5_hybrid(seed=823, key_head_dim=32)
    prompt_ids = tokenizer("word3 word4 word5", add_special_tokens=True).input_ids
    np.random.seed(909)
    _, ids_a, _, _ = _greedy_continuation(
        rt, tokenizer, prompt_ids, max_new_tokens=8, ignore_eos=True,
        temperature=0.7, top_p=0.9, repetition_penalty=1.15,
    )
    np.random.seed(909)
    _, ids_b, _, _ = _greedy_continuation(
        rt, tokenizer, prompt_ids, max_new_tokens=8, ignore_eos=True,
        temperature=0.7, top_p=0.9, repetition_penalty=1.15,
    )
    assert ids_a == ids_b
    assert len(ids_a) == 8
