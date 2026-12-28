"""Engine-matrix parsers + metric math (spec §6; no GPU, no downloads).

Covers the exact llama.cpp Gate-5b throughput line
``[ Prompt: 27.4 t/s | Generation: 12.4 t/s ]`` (findings-v2 §2) and the
``benchmark_*.json`` schema copied from ``results/v1-t4``.
"""
import json
import math
import os

import pytest

import benchmark_engines as be


# ---------------------------------------------------------------------------
# Output naming (E39): one file per (path, model), never a shared name
# ---------------------------------------------------------------------------

def test_default_output_path_keeps_v1_name():
    assert be.resolve_output_path("/out", "hf_eager", "bitnet") == \
        os.path.join("/out", "benchmark_hf_eager.json")


def test_explicit_output_file_wins():
    assert be.resolve_output_path("/out", "hf_eager", "qwen_4bit",
                                  "benchmark_hf_eager_qwen_4bit.json") == \
        os.path.join("/out", "benchmark_hf_eager_qwen_4bit.json")


def test_bitnet_and_qwen_eager_do_not_collide():
    a = be.resolve_output_path("/out", "hf_eager", "bitnet",
                               "benchmark_hf_eager_bitnet.json")
    b = be.resolve_output_path("/out", "hf_eager", "qwen_4bit",
                               "benchmark_hf_eager_qwen_4bit.json")
    assert a != b


# ---------------------------------------------------------------------------
# Energy (spec §7, contribution E)
# ---------------------------------------------------------------------------

def test_energy_fields_are_merged_into_summary():
    calls = [_call(100.0, 10, 2.0, 50, 0.1)]
    payload = be.build_benchmark_payload(
        "bitnet", "/ckpt", calls,
        energy={"energy_j": 12.5, "j_per_prompt": 12.5,
                "energy_scope": "generation loop incl. warmup prompts"})
    assert payload["summary"]["energy_j"] == 12.5
    assert payload["summary"]["energy_scope"].startswith("generation loop")


def test_measure_energy_uses_sampler_and_keeps_calls(monkeypatch):
    import energy as en
    calls = [{"decode_tokens": 10}, {"decode_tokens": 20}]

    class FakeSampler:
        def start(self):
            return self

        def stop(self):
            return en.EnergySample(joules=30.0, samples=5,
                                   mean_watts=150.0, duration_s=0.2)

    monkeypatch.setattr(en, "NvmlSampler", FakeSampler)
    fields = be._measure_energy(lambda: calls, n_prompts=2)
    assert fields["energy_j"] == 30.0
    assert fields["j_per_prompt"] == 15.0
    assert fields["tokens_per_joule"] == 1.0   # 30 tokens / 30 J
    assert fields.pop("_calls") is calls


def test_measure_energy_survives_unavailable_telemetry(monkeypatch):
    import energy as en

    class DeadSampler:
        def start(self):
            return self

        def stop(self):
            return None

    monkeypatch.setattr(en, "NvmlSampler", DeadSampler)
    fields = be._measure_energy(lambda: [{"decode_tokens": 1}], n_prompts=1)
    assert fields["energy_j"] is None and fields["j_per_prompt"] is None
    assert fields["_calls"] == [{"decode_tokens": 1}]



# ---------------------------------------------------------------------------
# llama.cpp parsing
# ---------------------------------------------------------------------------

def test_parse_llamacpp_exact_observed_line():
    line = "[ Prompt: 27.4 t/s | Generation: 12.4 t/s ]"
    parsed = be.parse_llamacpp_output(line)
    assert parsed["prompt_tok_s"] == pytest.approx(27.4)
    assert parsed["decode_tok_s"] == pytest.approx(12.4)


def test_parse_llamacpp_tolerates_noise_and_takes_last_run():
    text = (
        "llama.cpp build 1234\n"
        "[ Prompt: 20.0 t/s | Generation: 8.0 t/s ]\n"
        "some trailing log\n"
        "[ Prompt: 27.4 t/s | Generation: 12.4 t/s ]\n"
    )
    parsed = be.parse_llamacpp_output(text)
    assert parsed["prompt_tok_s"] == pytest.approx(27.4)
    assert parsed["decode_tok_s"] == pytest.approx(12.4)


def test_parse_llamacpp_optional_prompt_tokens():
    text = (
        "prompt eval time = 100.0 ms / 50 tokens (2.0 ms per token)\n"
        "[ Prompt: 500.0 t/s | Generation: 10.0 t/s ]"
    )
    parsed = be.parse_llamacpp_output(text)
    assert parsed["prompt_tokens"] == 50
    assert parsed["prompt_ms"] == pytest.approx(100.0)


def test_parse_llamacpp_returns_none_without_line():
    assert be.parse_llamacpp_output("no timings here") is None
    assert be.parse_llamacpp_output("") is None


def test_run_llamacpp_path_builds_required_flags(monkeypatch):
    captured = {}

    class _Proc:
        returncode = 0
        stdout = "ok\n[ Prompt: 27.4 t/s | Generation: 12.4 t/s ]\n"
        stderr = ""

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return _Proc()

    monkeypatch.setattr(be.subprocess, "run", fake_run)
    parsed = be.run_llamacpp_path(
        "llama-cli", "model.gguf", "hello", 32, ctx=1024
    )

    assert parsed["decode_tok_s"] == pytest.approx(12.4)
    cmd = captured["cmd"]
    i = cmd.index("-c")
    assert cmd[i:i + 6] == ["-c", "1024", "--flash-attn", "on", "-t", "2"]
    assert cmd[cmd.index("-n") + 1] == "32"
    assert cmd[cmd.index("-m") + 1] == "model.gguf"
    assert captured["kwargs"]["text"] is True


def test_calls_from_llamacpp_reconstructs_timing():
    parsed = {
        "prompt_tok_s": 100.0,
        "decode_tok_s": 10.0,
        "prompt_tokens": 50,
        "wall_s": 6.0,
    }
    call = be.calls_from_llamacpp(parsed, n_predict=20, example_idx=7)
    assert call["prefill_tokens"] == 50
    assert call["prefill_seconds"] == pytest.approx(0.5)
    assert call["ttft_ms"] == pytest.approx(500.0)
    assert call["decode_tokens"] == 20
    assert call["decode_seconds"] == pytest.approx(2.0)
    assert call["example_idx"] == 7


# ---------------------------------------------------------------------------
# Metric math
# ---------------------------------------------------------------------------

def _call(ttft_ms, decode_tokens, decode_seconds, prefill_tokens,
          prefill_seconds, peak_mem_mb=1024):
    return {
        "ttft_ms": ttft_ms,
        "decode_tokens": decode_tokens,
        "decode_seconds": decode_seconds,
        "prefill_tokens": prefill_tokens,
        "prefill_seconds": prefill_seconds,
        "peak_mem_mb": peak_mem_mb,
    }


def test_compute_metrics_known_values():
    calls = [
        _call(100.0, 10, 2.0, 50, 0.1, peak_mem_mb=1024),
        _call(300.0, 20, 2.0, 100, 0.2, peak_mem_mb=2048),
    ]
    m = be.compute_metrics(calls)

    assert set(m["ttft_ms"]) == {"mean", "std", "min", "max", "median"}
    assert m["ttft_ms"]["mean"] == pytest.approx(200.0)
    assert m["ttft_ms"]["median"] == pytest.approx(200.0)
    assert m["ttft_ms"]["std"] == pytest.approx(math.sqrt(20000.0))

    # 10/2.0 = 5 tok/s and 20/2.0 = 10 tok/s
    assert m["decode_tok_s"]["mean"] == pytest.approx(7.5)
    assert m["decode_tok_s"]["min"] == pytest.approx(5.0)
    assert m["decode_tok_s"]["max"] == pytest.approx(10.0)

    # 50/0.1 = 100/0.2 = 500 tok/s in both calls
    assert m["prefill_tok_s"]["mean"] == pytest.approx(500.0)

    # e2e = ttft + decode: 2100 ms, 2300 ms
    assert m["e2e_ms"]["mean"] == pytest.approx(2200.0)
    assert m["e2e_ms"]["std"] == pytest.approx(math.sqrt(20000.0))

    assert m["peak_memory_gb"]["mean"] == pytest.approx(1.5)
    assert m["total_generated_tokens"] == 30
    assert m["total_input_tokens"] == 150
    assert m["n_calls"] == 2


def test_compute_metrics_single_call_zero_std_and_zero_rates():
    m = be.compute_metrics([_call(0.0, 0, 0.0, 0, 0.0)])
    assert m["ttft_ms"]["std"] == 0.0
    assert m["prefill_tok_s"]["mean"] == 0.0
    assert m["n_valid_ttft"] == 0 and m["n_invalid_ttft"] == 1


def test_compute_metrics_excludes_invalid_prefill_rows_from_ttft_means():
    good = _call(100.0, 10, 1.0, 50, 0.1)
    bad = _call(0.0, 10, 1.0, 0, 0.0)
    m = be.compute_metrics([good, bad, bad])
    assert m["n_calls"] == 3
    assert m["n_valid_ttft"] == 1 and m["n_invalid_ttft"] == 2
    assert m["ttft_ms"]["mean"] == pytest.approx(100.0)
    assert m["prefill_tok_s"]["mean"] == pytest.approx(500.0)
    assert m["decode_tok_s"]["mean"] == pytest.approx(10.0)


def test_compute_metrics_rejects_empty():
    with pytest.raises(ValueError):
        be.compute_metrics([])


def test_compute_metrics_names_missing_key():
    bad = _call(1.0, 1, 1.0, 1, 1.0)
    del bad["decode_seconds"]
    with pytest.raises(KeyError, match="decode_seconds"):
        be.compute_metrics([bad])


# ---------------------------------------------------------------------------
# Output schema (must match results/v1-t4/benchmark_*.json)
# ---------------------------------------------------------------------------

def test_payload_schema_matches_v1_benchmark():
    calls = [
        _call(100.0, 10, 2.0, 50, 0.1),
        _call(300.0, 20, 2.0, 100, 0.2),
    ]
    payload = be.build_benchmark_payload(
        model_type="bitnet",
        checkpoint="/runs/best/final",
        calls=calls,
        max_new_tokens=128,
        warmup_examples=3,
    )
    summary = payload["summary"]
    assert set(summary) == {
        "model_type", "checkpoint", "num_examples", "max_new_tokens",
        "warmup_examples", "first_token_latency_ms", "end_to_end_latency_ms",
        "prefill_tok_s", "decode_tok_s", "peak_memory_gb",
        "total_generated_tokens",
    }
    for block in ("first_token_latency_ms", "end_to_end_latency_ms",
                  "prefill_tok_s", "decode_tok_s", "peak_memory_gb"):
        assert set(summary[block]) == {"mean", "std", "min", "max", "median"}
    assert summary["num_examples"] == 2
    assert summary["total_generated_tokens"] == 30

    row = payload["per_example"][0]
    assert set(row) == {
        "input_tokens", "output_tokens", "ttft_ms", "total_time_ms",
        "prefill_tok_s", "decode_tok_s", "peak_memory_gb",
        "generated_text", "example_idx",
    }
    assert row["output_tokens"] == 10
    assert row["total_time_ms"] == pytest.approx(2100.0)
    # JSON round-trip keeps the same shape (what the CLI writes)
    assert json.loads(json.dumps(payload))["summary"]["num_examples"] == 2


# ---------------------------------------------------------------------------
# Prompt JSONL loading
# ---------------------------------------------------------------------------

def test_load_prompts_accepts_objects_and_bare_strings(tmp_path):
    path = tmp_path / "dev.jsonl"
    path.write_text(
        '{"prompt": "SELECT 1"}\n'
        '\n'
        '"SELECT 2"\n'
        '{"text": "SELECT 3", "db_id": "x"}\n',
        encoding="utf-8",
    )
    assert be.load_prompts(str(path)) == ["SELECT 1", "SELECT 2", "SELECT 3"]


def test_load_prompts_resolves_split_directory(tmp_path):
    (tmp_path / "dev.jsonl").write_text('{"prompt": "only"}\n')
    (tmp_path / "val.jsonl").write_text('{"prompt": "wrong split"}\n')
    assert be.load_prompts(str(tmp_path)) == ["only"]


def test_load_prompts_rejects_object_without_prompt_text(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"db_id": "x"}\n')
    with pytest.raises(ValueError, match="none of"):
        be.load_prompts(str(path))


def test_load_prompts_missing_path_raises():
    with pytest.raises(FileNotFoundError):
        be.load_prompts(os.path.join("does", "not", "exist.jsonl"))


def test_run_llamacpp_path_appends_lora_flag(monkeypatch):
    captured = {}

    class _Proc:
        returncode = 0
        stdout = "ok\n[ Prompt: 27.4 t/s | Generation: 12.4 t/s ]\n"
        stderr = ""

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        return _Proc()

    monkeypatch.setattr(be.subprocess, "run", fake_run)
    be.run_llamacpp_path("llama-cli", "model.gguf", "hello", 32,
                         lora_path="/tmp/r32_lora.gguf")
    cmd = captured["cmd"]
    assert cmd[cmd.index("--lora") + 1] == "/tmp/r32_lora.gguf"


def test_run_llamacpp_path_is_greedy(monkeypatch):
    captured = {}

    class _Proc:
        returncode = 0
        stdout = "ok\n[ Prompt: 27.4 t/s | Generation: 12.4 t/s ]\n"
        stderr = ""

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        return _Proc()

    monkeypatch.setattr(be.subprocess, "run", fake_run)
    be.run_llamacpp_path("llama-cli", "model.gguf", "hello", 32)
    cmd = captured["cmd"]
    assert cmd[cmd.index("--temp") + 1] == "0"
    assert cmd[cmd.index("--seed") + 1] == "42"
