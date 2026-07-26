"""Generate text from a trained JimmyLabs checkpoint.

Usage:
    python scripts/generate.py --checkpoint checkpoints/best_model.pt --prompt "\n" \
        --max_new_tokens 400 --temperature 0.8 --top_k 40 [--use_cache]

Loads the model config straight from the checkpoint (a checkpoint is self-describing),
restores the trained weights, and generates with the autoregressive sampler — naive by
default, or KV-cached with --use_cache (same tokens, fewer FLOPs; see docs/12_INFERENCE.md
and benchmarks/002_kv_cache.md).
"""
import os
import argparse
from pathlib import Path

import torch

from jimmylabs.model.config import GPTConfig
from jimmylabs.model.gpt import GPT
from jimmylabs.inference.generate import generate
from jimmylabs.tokenizer.char import CharTokenizer
from jimmylabs.training.checkpoint import load_checkpoint
from jimmylabs.utils.seed import seed_everything


def read_checkpoint_config(path: str) -> dict:
    """Read the config dict out of a checkpoint WITHOUT building a model first.

    A checkpoint is self-describing, so nothing needs to be guessed to read it. This used
    to construct a throwaway GPT with v0.1's shape hardcoded (vocab 65, L=4, h=4, C=128,
    block=128) purely to hand `load_checkpoint` something to fill, which meant
    `scripts/generate.py` raised a size-mismatch error on every checkpoint that was not
    exactly v0.1-shaped — it worked only by coincidence. A plain `torch.load` of the raw
    dict is both correct and cheaper (standing rules 6 and 7).

    Raises:
        FileNotFoundError: if the checkpoint is missing — never fall back to an untrained
            model, which would emit plausible-looking garbage and hide the real problem.
        KeyError: if the checkpoint carries no config, which means it cannot be trusted to
            describe itself.
    """
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. Train one first (python scripts/train.py)."
        )
    raw = torch.load(path, map_location='cpu', weights_only=True)
    if 'config' not in raw:
        raise KeyError(
            f"Checkpoint {path} has no 'config' key, so its architecture is unknown. "
            "Re-save it with jimmylabs.training.checkpoint.save_checkpoint."
        )
    return raw['config']


def main():
    p = argparse.ArgumentParser(description="Generate text from a trained checkpoint")
    p.add_argument('--checkpoint', default='checkpoints/best_model.pt')
    p.add_argument('--meta', default='datasets/shakespeare/meta.json')
    p.add_argument('--prompt', default='\n')
    p.add_argument('--max_new_tokens', type=int, default=400)
    p.add_argument('--temperature', type=float, default=0.8)
    p.add_argument('--top_k', type=int, default=40)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--use_cache', action='store_true',
                   help='Generate with the KV cache (identical tokens, fewer FLOPs). '
                        'Default off, so existing behavior is unchanged unless requested.')
    p.add_argument('--out', default='outputs/trained_shakespeare_sample.txt')
    args = p.parse_args()

    device = 'mps' if torch.backends.mps.is_available() else 'cpu'

    # A checkpoint is self-describing: read the config it was trained with, then build the
    # model to match. No dummy model, no assumed shape (standing rules 6 and 7).
    cfg = read_checkpoint_config(args.checkpoint)
    config = GPTConfig(
        vocab_size=cfg['vocab_size'], n_layer=cfg['n_layer'], n_head=cfg['n_head'],
        n_embd=cfg['n_embd'], block_size=cfg['block_size'],
        dropout=0.0, weight_tying=cfg.get('weight_tying', True),
    )
    model = GPT(config)
    step, val_loss, _ = load_checkpoint(args.checkpoint, model)
    model.to(device).eval()

    # Seed AFTER loading, not before: load_checkpoint restores the RNG state saved in the
    # checkpoint (checkpoint.py:34), so seeding first meant --seed was silently discarded
    # and every run reproduced the trainer's RNG state instead of the one asked for.
    seed_everything(args.seed)

    if not Path(args.meta).exists():
        raise FileNotFoundError(
            f"Tokenizer metadata not found: {args.meta}. It is written by "
            "scripts/prepare_data.py alongside the dataset."
        )
    tokenizer = CharTokenizer.load(args.meta)

    idx = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long, device=device)
    out = generate(model, idx, max_new_tokens=args.max_new_tokens,
                   temperature=args.temperature, top_k=args.top_k,
                   use_cache=args.use_cache)
    text = tokenizer.decode(out[0].tolist())

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        f.write(text)

    print(f"checkpoint: {args.checkpoint}  (step {step}, val_loss {val_loss:.4f})")
    print(f"config: L={config.n_layer} h={config.n_head} C={config.n_embd} "
          f"block={config.block_size} vocab={config.vocab_size}")
    print(f"temperature {args.temperature}, top_k {args.top_k}, seed {args.seed}, "
          f"kv_cache {'on' if args.use_cache else 'off'}\n")
    print("--- trained sample ---")
    print(text)
    print("----------------------")
    print(f"saved -> {args.out}")


if __name__ == '__main__':
    main()
