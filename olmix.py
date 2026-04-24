#!/usr/bin/env python3
"""
olmix - Data mixing CLI for Megatron-LM training on clusters.

Based on Olmix paper principles:
  - Configurable mixing strategies (proportional, uniform, temperature-scaled)
  - Mixture reuse: only recompute ratios for changed domains (saves ~74% compute)
  - Megatron-LM compatible export
"""

import argparse
import json
import math
import os
import struct
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

CONFIG_DEFAULT = "mixture.json"

# Megatron MMapIndexedDataset .idx magic bytes
_IDX_MAGIC = b"MMIDIDX\x00\x00"

# Megatron dtype codes -> bytes per token
_DTYPE_SIZES = {1: 1, 2: 2, 3: 4, 4: 4, 5: 8, 6: 8, 7: 2, 8: 1}


# ---------------------------------------------------------------------------
# Token counting
# ---------------------------------------------------------------------------

def count_tokens_megatron(prefix: str) -> Optional[int]:
    """Count total tokens from a Megatron .idx file given a dataset prefix."""
    idx_path = prefix if prefix.endswith(".idx") else prefix + ".idx"
    if not os.path.exists(idx_path):
        return None
    try:
        with open(idx_path, "rb") as f:
            if f.read(9) != _IDX_MAGIC:
                return None
            f.read(8)  # version
            f.read(1)  # dtype_code
            num_sequences = struct.unpack("<Q", f.read(8))[0]
            f.read(8)  # num_documents
            sizes = struct.unpack(f"<{num_sequences}I", f.read(4 * num_sequences))
        return sum(sizes)
    except Exception:
        return None


def estimate_tokens_from_bin(prefix: str, avg_token_bytes: float = 4.0) -> Optional[int]:
    """Rough token estimate from .bin file size as fallback."""
    bin_path = prefix if prefix.endswith(".bin") else prefix + ".bin"
    if not os.path.exists(bin_path):
        return None
    return int(os.path.getsize(bin_path) / avg_token_bytes)


def resolve_token_count(prefix: str) -> Optional[int]:
    count = count_tokens_megatron(prefix)
    if count is not None:
        return count
    return estimate_tokens_from_bin(prefix)


# ---------------------------------------------------------------------------
# Config I/O
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    if not os.path.exists(path):
        print(f"Error: config not found: {path}", file=sys.stderr)
        sys.exit(1)
    with open(path) as f:
        return json.load(f)


def save_config(cfg: dict, path: str):
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"Saved: {path}")


def empty_config(strategy: str, temperature: float) -> dict:
    return {
        "strategy": strategy,
        "temperature": temperature,
        "domains": {},
        "ratios": {},
        "updated_at": None,
    }


# ---------------------------------------------------------------------------
# Mixing ratio computation
# ---------------------------------------------------------------------------

def compute_ratios(domains: dict, strategy: str, temperature: float) -> dict:
    """
    domains: {name: {"path": ..., "tokens": int, "weight": float|None}}
    Returns normalized ratios {name: float}.
    """
    names = list(domains.keys())
    tokens = {n: domains[n].get("tokens") or 0 for n in names}

    if strategy == "uniform":
        raw = {n: 1.0 for n in names}

    elif strategy == "proportional":
        total = sum(tokens.values()) or 1
        raw = {n: tokens[n] / total for n in names}

    elif strategy == "temperature":
        total = sum(tokens.values()) or 1
        props = {n: tokens[n] / total for n in names}
        raw = {n: props[n] ** (1.0 / temperature) for n in names}

    elif strategy == "custom":
        raw = {n: domains[n].get("weight") or 1.0 for n in names}

    else:
        print(f"Unknown strategy: {strategy}", file=sys.stderr)
        sys.exit(1)

    total_raw = sum(raw.values()) or 1.0
    return {n: raw[n] / total_raw for n in names}


def reuse_and_update(old_ratios: dict, old_domains: dict, new_domains: dict,
                     strategy: str, temperature: float) -> dict:
    """
    Mixture reuse: keep ratios for unchanged domains, recompute only for new/modified.
    Unchanged = same path and same token count.
    """
    unchanged, changed = {}, {}
    for name, info in new_domains.items():
        old = old_domains.get(name)
        if (old and old.get("path") == info.get("path")
                and old.get("tokens") == info.get("tokens")
                and name in old_ratios):
            unchanged[name] = old_ratios[name]
        else:
            changed[name] = info

    recomputed_domains = {**{n: new_domains[n] for n in unchanged}, **changed}
    recomputed_ratios = compute_ratios(recomputed_domains, strategy, temperature)

    # Scale unchanged ratios to preserve their relative proportions,
    # absorbing budget from removed/changed domains.
    if unchanged:
        unchanged_sum = sum(unchanged.values())
        unchanged_recomputed_sum = sum(recomputed_ratios[n] for n in unchanged)
        # Blend: unchanged keep their relative share, changed fill the rest
        scale = unchanged_sum / (unchanged_sum + sum(
            recomputed_ratios[n] for n in changed)) if changed else 1.0
        blended = {}
        for n in unchanged:
            blended[n] = (unchanged[n] / unchanged_sum) * scale * unchanged_sum
        for n in changed:
            blended[n] = recomputed_ratios[n] * (1.0 - scale) if changed else recomputed_ratios[n]
        total = sum(blended.values()) or 1.0
        return {n: v / total for n, v in blended.items()}

    return recomputed_ratios


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_init(args):
    if os.path.exists(args.config) and not args.force:
        print(f"Config already exists: {args.config}  (use --force to overwrite)")
        sys.exit(1)

    cfg = empty_config(args.strategy, args.temperature)

    for spec in (args.domains or []):
        parts = spec.split(":", 1)
        if len(parts) != 2:
            print(f"Bad domain spec '{spec}', expected name:path"); sys.exit(1)
        name, path = parts
        tokens = resolve_token_count(path)
        cfg["domains"][name] = {"path": path, "tokens": tokens, "weight": None}
        if tokens is None:
            print(f"  Warning: could not count tokens for '{name}' at {path}")
        else:
            print(f"  {name}: {tokens:,} tokens")

    if cfg["domains"]:
        cfg["ratios"] = compute_ratios(cfg["domains"], cfg["strategy"], cfg["temperature"])
        cfg["updated_at"] = datetime.utcnow().isoformat()

    save_config(cfg, args.config)


def cmd_add(args):
    cfg = load_config(args.config)
    reuse = not args.no_reuse

    for spec in args.domains:
        parts = spec.split(":", 1)
        if len(parts) != 2:
            print(f"Bad domain spec '{spec}', expected name:path"); sys.exit(1)
        name, path = parts
        tokens = resolve_token_count(path)
        cfg["domains"][name] = {"path": path, "tokens": tokens, "weight": None}
        status = f"{tokens:,} tokens" if tokens else "token count unknown"
        print(f"  Added '{name}': {status}")

    if reuse and cfg["ratios"]:
        cfg["ratios"] = reuse_and_update(
            cfg["ratios"], cfg["domains"], cfg["domains"],
            cfg["strategy"], cfg["temperature"]
        )
        print("  Mixture reuse applied (only new domains recomputed)")
    else:
        cfg["ratios"] = compute_ratios(cfg["domains"], cfg["strategy"], cfg["temperature"])

    cfg["updated_at"] = datetime.utcnow().isoformat()
    save_config(cfg, args.config)


def cmd_remove(args):
    cfg = load_config(args.config)
    for name in args.domains:
        if name not in cfg["domains"]:
            print(f"  Warning: domain '{name}' not found")
            continue
        del cfg["domains"][name]
        cfg["ratios"].pop(name, None)
        print(f"  Removed '{name}'")

    if cfg["domains"]:
        cfg["ratios"] = reuse_and_update(
            {k: v for k, v in cfg["ratios"].items() if k in cfg["domains"]},
            cfg["domains"], cfg["domains"],
            cfg["strategy"], cfg["temperature"]
        )

    cfg["updated_at"] = datetime.utcnow().isoformat()
    save_config(cfg, args.config)


def cmd_scan(args):
    """Auto-discover Megatron datasets under a directory."""
    cfg = load_config(args.config) if os.path.exists(args.config) else empty_config(
        args.strategy or "temperature", args.temperature or 0.7)
    root = Path(args.dir)
    found = 0
    for idx_file in sorted(root.rglob("*.idx")):
        prefix = str(idx_file)[:-4]
        name = idx_file.stem
        if name in cfg["domains"] and not args.update:
            continue
        tokens = count_tokens_megatron(prefix)
        cfg["domains"][name] = {"path": prefix, "tokens": tokens, "weight": None}
        print(f"  Found '{name}': {tokens:,} tokens" if tokens else f"  Found '{name}': token count unknown")
        found += 1

    if found == 0:
        print("No new datasets found.")
        return

    cfg["ratios"] = compute_ratios(cfg["domains"], cfg["strategy"], cfg["temperature"])
    cfg["updated_at"] = datetime.utcnow().isoformat()
    save_config(cfg, args.config)


def cmd_compute(args):
    """Full recompute of all mixing ratios (no reuse)."""
    cfg = load_config(args.config)

    if args.refresh_tokens:
        for name, info in cfg["domains"].items():
            tokens = resolve_token_count(info["path"])
            if tokens is not None:
                cfg["domains"][name]["tokens"] = tokens

    cfg["ratios"] = compute_ratios(cfg["domains"], cfg["strategy"], cfg["temperature"])
    cfg["updated_at"] = datetime.utcnow().isoformat()
    save_config(cfg, args.config)
    _print_ratios(cfg["ratios"])


def cmd_update(args):
    """Mixture reuse: refresh token counts and recompute only changed domains."""
    cfg = load_config(args.config)
    old_domains = {k: dict(v) for k, v in cfg["domains"].items()}
    old_ratios = dict(cfg["ratios"])

    changed_count = 0
    for name, info in cfg["domains"].items():
        new_tokens = resolve_token_count(info["path"])
        if new_tokens is not None and new_tokens != info.get("tokens"):
            cfg["domains"][name]["tokens"] = new_tokens
            changed_count += 1

    if changed_count == 0:
        print("No domains changed — ratios unchanged.")
        return

    print(f"  {changed_count} domain(s) changed, reusing ratios for the rest")
    cfg["ratios"] = reuse_and_update(
        old_ratios, old_domains, cfg["domains"],
        cfg["strategy"], cfg["temperature"]
    )
    cfg["updated_at"] = datetime.utcnow().isoformat()
    save_config(cfg, args.config)
    _print_ratios(cfg["ratios"])


def cmd_set_tokens(args):
    cfg = load_config(args.config)
    if args.domain not in cfg["domains"]:
        print(f"Domain '{args.domain}' not found"); sys.exit(1)
    cfg["domains"][args.domain]["tokens"] = args.tokens
    cfg["ratios"] = compute_ratios(cfg["domains"], cfg["strategy"], cfg["temperature"])
    cfg["updated_at"] = datetime.utcnow().isoformat()
    save_config(cfg, args.config)


def cmd_set_weight(args):
    """Set a custom weight for a domain (only active with --strategy custom)."""
    cfg = load_config(args.config)
    if args.domain not in cfg["domains"]:
        print(f"Domain '{args.domain}' not found"); sys.exit(1)
    cfg["domains"][args.domain]["weight"] = args.weight
    if cfg["strategy"] != "custom":
        print(f"  Note: custom weight stored but strategy is '{cfg['strategy']}'. "
              "Use `olmix compute --strategy custom` to activate.")
    else:
        cfg["ratios"] = compute_ratios(cfg["domains"], cfg["strategy"], cfg["temperature"])
        cfg["updated_at"] = datetime.utcnow().isoformat()
    save_config(cfg, args.config)


def cmd_export(args):
    cfg = load_config(args.config)
    if not cfg["ratios"]:
        print("No ratios computed yet. Run `olmix compute` first."); sys.exit(1)

    ratios = cfg["ratios"]
    domains = cfg["domains"]
    fmt = args.format

    if fmt in ("megatron", "megatron-blend"):
        flag = "--data-blend" if fmt == "megatron-blend" else "--data-path"
        parts = []
        for name, ratio in sorted(ratios.items(), key=lambda x: -x[1]):
            path = domains[name]["path"]
            parts.append(f"{ratio:.6f} {path}")
        line = f"{flag} " + " ".join(parts)
        if args.output:
            with open(args.output, "w") as f:
                f.write(line + "\n")
            print(f"Exported to {args.output}")
        else:
            print(line)

    elif fmt == "json":
        out = {name: {"ratio": ratios[name], "path": domains[name]["path"],
                      "tokens": domains[name].get("tokens")}
               for name in ratios}
        text = json.dumps(out, indent=2)
        if args.output:
            with open(args.output, "w") as f:
                f.write(text)
            print(f"Exported to {args.output}")
        else:
            print(text)

    elif fmt == "sbatch":
        _export_sbatch(cfg, args.output or "train_megatron.sh", args)

    else:
        print(f"Unknown format: {fmt}"); sys.exit(1)


def _export_sbatch(cfg: dict, out_path: str, args):
    ratios = cfg["ratios"]
    domains = cfg["domains"]
    data_parts = " ".join(
        f"{ratios[n]:.6f} {domains[n]['path']}"
        for n in sorted(ratios, key=lambda x: -ratios[x])
    )
    nodes = getattr(args, "nodes", 1)
    gpus = getattr(args, "gpus_per_node", 8)
    script = f"""#!/bin/bash
#SBATCH --job-name=megatron_train
#SBATCH --nodes={nodes}
#SBATCH --ntasks-per-node={gpus}
#SBATCH --gpus-per-node={gpus}
#SBATCH --output=logs/%x_%j.out

# Generated by olmix on {datetime.utcnow().isoformat()}
# Strategy: {cfg['strategy']}  Temperature: {cfg['temperature']}

DATA_PATH="{data_parts}"

torchrun --nproc_per_node={gpus} \\
  pretrain_gpt.py \\
  --data-path $DATA_PATH \\
  --num-layers 24 \\
  --hidden-size 1024 \\
  --num-attention-heads 16 \\
  --seq-length 2048 \\
  --micro-batch-size 4 \\
  --global-batch-size 512 \\
  # ... add remaining Megatron args here
"""
    with open(out_path, "w") as f:
        f.write(script)
    try:
        os.chmod(out_path, 0o755)
    except OSError:
        pass
    print(f"sbatch script written to {out_path}")


def cmd_status(args):
    cfg = load_config(args.config)
    print(f"\n{'─'*60}")
    print(f"  Config:    {args.config}")
    print(f"  Strategy:  {cfg['strategy']}  (temperature={cfg['temperature']})")
    print(f"  Updated:   {cfg.get('updated_at') or 'never'}")
    print(f"  Domains:   {len(cfg['domains'])}")
    print(f"{'─'*60}")
    _print_ratios(cfg["ratios"], cfg["domains"])
    print(f"{'─'*60}\n")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _print_ratios(ratios: dict, domains: dict = None):
    if not ratios:
        print("  (no ratios)")
        return
    bar_width = 30
    for name, ratio in sorted(ratios.items(), key=lambda x: -x[1]):
        bar = "█" * int(ratio * bar_width)
        tokens = ""
        if domains and domains.get(name, {}).get("tokens"):
            tokens = f"  {domains[name]['tokens']:>15,} tok"
        print(f"  {name:<25} {ratio:.4f}  {bar:<{bar_width}}{tokens}")


# ---------------------------------------------------------------------------
# CLI setup
# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(
        prog="olmix",
        description="Data mixing for Megatron-LM — based on Olmix paper principles.",
    )
    p.add_argument("--config", default=CONFIG_DEFAULT,
                   help=f"Path to mixture config JSON (default: {CONFIG_DEFAULT})")
    sub = p.add_subparsers(dest="command", required=True)

    # init
    pi = sub.add_parser("init", help="Create a new mixture config")
    pi.add_argument("--domains", nargs="*", metavar="NAME:PATH",
                    help="Initial domains as name:path pairs")
    pi.add_argument("--strategy", default="temperature",
                    choices=["proportional", "uniform", "temperature", "custom"])
    pi.add_argument("--temperature", type=float, default=0.7,
                    help="Temperature for scaling (0<T<=1, lower=more uniform)")
    pi.add_argument("--force", action="store_true", help="Overwrite existing config")

    # add
    pa = sub.add_parser("add", help="Add domain(s), with mixture reuse by default")
    pa.add_argument("domains", nargs="+", metavar="NAME:PATH")
    pa.add_argument("--no-reuse", action="store_true",
                    help="Full recompute instead of mixture reuse")

    # remove
    pr = sub.add_parser("remove", help="Remove domain(s)")
    pr.add_argument("domains", nargs="+", metavar="NAME")

    # scan
    ps = sub.add_parser("scan", help="Auto-discover Megatron datasets in a directory")
    ps.add_argument("dir", help="Root directory to scan for .idx files")
    ps.add_argument("--update", action="store_true",
                    help="Update token counts for already-known domains")
    ps.add_argument("--strategy", default=None,
                    choices=["proportional", "uniform", "temperature", "custom"])
    ps.add_argument("--temperature", type=float, default=None)

    # compute
    pc = sub.add_parser("compute", help="Full recompute of all mixing ratios")
    pc.add_argument("--strategy", default=None,
                    choices=["proportional", "uniform", "temperature", "custom"])
    pc.add_argument("--temperature", type=float, default=None)
    pc.add_argument("--refresh-tokens", action="store_true",
                    help="Re-read token counts from .idx files before computing")

    # update
    sub.add_parser("update", help="Mixture reuse: recompute only changed domains")

    # set-tokens
    pt = sub.add_parser("set-tokens", help="Manually set token count for a domain")
    pt.add_argument("domain")
    pt.add_argument("tokens", type=int)

    # set-weight
    pw = sub.add_parser("set-weight", help="Set custom weight for a domain")
    pw.add_argument("domain")
    pw.add_argument("weight", type=float)

    # export
    pe = sub.add_parser("export", help="Export mixing ratios for Megatron or SLURM")
    pe.add_argument("--format", default="megatron",
                    choices=["megatron", "megatron-blend", "json", "sbatch"],
                    help="Output format (default: megatron --data-path)")
    pe.add_argument("--output", "-o", help="Write to file instead of stdout")
    pe.add_argument("--nodes", type=int, default=1, help="[sbatch] number of nodes")
    pe.add_argument("--gpus-per-node", type=int, default=8, help="[sbatch] GPUs per node")

    # status
    sub.add_parser("status", help="Show current mixture configuration")

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()

    # Allow --strategy/--temperature overrides in compute/scan
    if args.command == "compute":
        if args.strategy or args.temperature:
            cfg = load_config(args.config)
            if args.strategy:
                cfg["strategy"] = args.strategy
            if args.temperature is not None:
                cfg["temperature"] = args.temperature
            save_config(cfg, args.config)

    dispatch = {
        "init": cmd_init,
        "add": cmd_add,
        "remove": cmd_remove,
        "scan": cmd_scan,
        "compute": cmd_compute,
        "update": cmd_update,
        "set-tokens": cmd_set_tokens,
        "set-weight": cmd_set_weight,
        "export": cmd_export,
        "status": cmd_status,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
