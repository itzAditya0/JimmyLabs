"""Smoke + equivalence tests that actually RUN scripts/generate.py end-to-end.

Why this exists: three bugs have shipped in this project because a script was never
executed by a test — a NameError in train.py, a missing import in benchmark.py, and a
hardcoded-shape assumption in generate.py. The third one was still live when this file was
written: generate.py built a throwaway GPT with v0.1's shape hardcoded just to read the
checkpoint's config, so it raised a size-mismatch error on every checkpoint that was not
exactly L=4/h=4/C=128/block=128/vocab=65. Every unit test passed, because none of them ran
the script. The fixtures below deliberately use a *differently shaped* model (L=2, h=2,
C=32, block=16) so that class of bug cannot come back unnoticed.

The equivalence test is the script-level counterpart to tests/test_kv_cache.py: --use_cache
must be a pure speed knob. If it changes the generated text, it is a bug, not an
optimization (standing rule 5).
"""
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]

# Deliberately NOT v0.1's shape — see module docstring.
TINY_CFG = dict(vocab_size=0, n_layer=2, n_head=2, n_embd=32, block_size=16,
                dropout=0.0, weight_tying=True)


@pytest.fixture
def checkpoint_and_meta(tmp_path):
    """A real (untrained) checkpoint plus tokenizer metadata, written to disk.

    Untrained is fine: these tests assert the script *runs* and that the two generation
    paths *agree*, neither of which depends on the weights being any good.
    """
    from jimmylabs.model.config import GPTConfig
    from jimmylabs.model.gpt import GPT
    from jimmylabs.tokenizer.char import CharTokenizer
    from jimmylabs.training.checkpoint import save_checkpoint

    corpus = "\n" + " abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ,.:;!?'-"
    tokenizer = CharTokenizer(corpus=corpus)
    meta_path = tmp_path / "meta.json"
    tokenizer.save(str(meta_path))

    cfg = dict(TINY_CFG, vocab_size=tokenizer.vocab_size)
    torch.manual_seed(0)
    model = GPT(GPTConfig(**cfg))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ckpt_path = tmp_path / "tiny.pt"
    save_checkpoint(str(ckpt_path), model, optimizer, cfg, step=1, val_loss=1.23)

    return ckpt_path, meta_path


def run_generate(ckpt, meta, out, *extra, timeout=300):
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "generate.py"),
         "--checkpoint", str(ckpt), "--meta", str(meta), "--out", str(out), *extra],
        capture_output=True, text=True, cwd=REPO_ROOT, timeout=timeout,
    )


def test_generate_script_runs_with_kv_cache(checkpoint_and_meta, tmp_path):
    """The headline smoke test: --use_cache runs end-to-end and writes real output."""
    ckpt, meta = checkpoint_and_meta
    out = tmp_path / "sample.txt"

    result = run_generate(ckpt, meta, out, "--max_new_tokens", "40", "--seed", "7",
                          "--use_cache")

    assert result.returncode == 0, (
        f"generate.py --use_cache crashed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
    assert "kv_cache on" in result.stdout, result.stdout
    assert out.exists(), "no sample file was written"
    assert len(out.read_text(encoding="utf-8")) > 0, "sample file is empty"


def test_generate_script_runs_without_kv_cache(checkpoint_and_meta, tmp_path):
    """Default path must keep working — --use_cache is opt-in."""
    ckpt, meta = checkpoint_and_meta
    out = tmp_path / "sample.txt"

    result = run_generate(ckpt, meta, out, "--max_new_tokens", "40", "--seed", "7")

    assert result.returncode == 0, (
        f"generate.py crashed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
    assert "kv_cache off" in result.stdout, result.stdout
    assert out.exists()


@pytest.mark.parametrize("max_new_tokens", [
    8,    # stays inside block_size=16
    100,  # well past it, where the cache must stop being reused (ADR-0004)
])
def test_kv_cache_produces_identical_text_at_script_level(checkpoint_and_meta, tmp_path,
                                                          max_new_tokens):
    """THE equivalence gate: --use_cache is a speed knob, never a behavior change.

    Parametrized across the block_size boundary on purpose. Generating past block_size is
    exactly where cached and naive generation used to silently disagree — the cache kept
    K/V frozen at the absolute positions they were first embedded at while the naive path
    re-based its sliding window (ADR-0004). Identical text must hold on BOTH sides of that
    boundary, so this test would fail if that regression returned.
    """
    ckpt, meta = checkpoint_and_meta
    out_naive, out_cached = tmp_path / "naive.txt", tmp_path / "cached.txt"
    common = ["--max_new_tokens", str(max_new_tokens), "--seed", "1234",
              "--temperature", "0.8", "--top_k", "40"]

    r_naive = run_generate(ckpt, meta, out_naive, *common)
    r_cached = run_generate(ckpt, meta, out_cached, *common, "--use_cache")

    assert r_naive.returncode == 0, r_naive.stderr
    assert r_cached.returncode == 0, r_cached.stderr

    naive_text = out_naive.read_text(encoding="utf-8")
    cached_text = out_cached.read_text(encoding="utf-8")
    assert naive_text == cached_text, (
        f"--use_cache changed the generated text at max_new_tokens={max_new_tokens}.\n"
        f"naive : {naive_text!r}\ncached: {cached_text!r}"
    )


def test_generate_script_reads_shape_from_checkpoint(checkpoint_and_meta, tmp_path):
    """Regression test for the hardcoded-shape bug (standing rules 6 and 7).

    The fixture checkpoint is L=2/h=2/C=32/block=16, which is NOT v0.1's shape. Before the
    fix this raised a size mismatch, because the script assumed v0.1 to read the config.
    The script must report the shape it actually found in the artifact.
    """
    ckpt, meta = checkpoint_and_meta
    result = run_generate(ckpt, meta, tmp_path / "s.txt", "--max_new_tokens", "5")

    assert result.returncode == 0, (
        f"generate.py could not read a non-v0.1 checkpoint:\n{result.stdout}\n{result.stderr}"
    )
    assert "L=2 h=2 C=32 block=16" in result.stdout, (
        f"script did not report the checkpoint's real config:\n{result.stdout}"
    )


def test_seed_flag_actually_controls_sampling(checkpoint_and_meta, tmp_path):
    """--seed must mean something.

    load_checkpoint restores the RNG state stored in the checkpoint, so seeding before the
    load silently discarded --seed and every run replayed the trainer's RNG state instead.
    Different seeds must now give different text.
    """
    ckpt, meta = checkpoint_and_meta
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    common = ["--max_new_tokens", "60", "--temperature", "0.8", "--top_k", "40"]

    assert run_generate(ckpt, meta, a, *common, "--seed", "7").returncode == 0
    assert run_generate(ckpt, meta, b, *common, "--seed", "999").returncode == 0

    assert a.read_text(encoding="utf-8") != b.read_text(encoding="utf-8"), (
        "different --seed values produced identical text, so --seed is being ignored"
    )


def test_same_seed_is_reproducible(checkpoint_and_meta, tmp_path):
    """The other half of the seed contract: same seed, same text."""
    ckpt, meta = checkpoint_and_meta
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    common = ["--max_new_tokens", "40", "--seed", "42", "--temperature", "0.8"]

    assert run_generate(ckpt, meta, a, *common).returncode == 0
    assert run_generate(ckpt, meta, b, *common).returncode == 0

    assert a.read_text(encoding="utf-8") == b.read_text(encoding="utf-8")


def test_missing_checkpoint_fails_loudly(tmp_path):
    """Standing rule 1: a missing checkpoint must raise, never silently generate garbage."""
    result = run_generate(tmp_path / "nope.pt", tmp_path / "meta.json", tmp_path / "o.txt",
                          "--max_new_tokens", "5", timeout=120)

    assert result.returncode != 0, "generate.py should fail when the checkpoint is missing"
    assert "not found" in (result.stdout + result.stderr).lower()
