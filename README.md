# olmix

A command-line tool for managing data mixing ratios in large language model pre-training, designed for use with [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) on GPU clusters.

Implements the key ideas from the [Olmix paper](https://arxiv.org/abs/2602.12237):
- **Configurable mixing strategies** — proportional, uniform, temperature-scaled, or custom weights
- **Mixture reuse** — when your domain set changes, only recompute ratios for affected domains (~74% compute savings)
- **Megatron-LM export** — outputs ready-to-use `--data-path` arguments or a full SLURM `sbatch` script

---

## Installation

No dependencies beyond Python 3.7+ standard library.

```bash
git clone https://github.com/BirgerMoell/olmix.git
cd olmix
chmod +x olmix.py
```

Optionally alias it:

```bash
alias olmix="python3 /path/to/olmix.py"
```

---

## Quick Start

```bash
# 1. Initialize a mixture with your domains (name:path pairs)
python3 olmix.py init \
  --strategy temperature --temperature 0.7 \
  --domains web:/data/web code:/data/code books:/data/books

# 2. Check the computed ratios
python3 olmix.py status

# 3. Export Megatron-compatible --data-path argument
python3 olmix.py export --format megatron
```

---

## Commands

### `init` — Create a new mixture config

```bash
python3 olmix.py init \
  --domains web:/data/web code:/data/code books:/data/books \
  --strategy temperature \
  --temperature 0.7
```

Creates `mixture.json` in the current directory. Token counts are read automatically from Megatron `.idx` files if present.

Options:
- `--strategy` — mixing strategy: `temperature` (default), `proportional`, `uniform`, `custom`
- `--temperature` — temperature value for scaling (default: `0.7`). Lower = more uniform; `1.0` = proportional
- `--config` — path to config file (default: `mixture.json`)
- `--force` — overwrite existing config

---

### `scan` — Auto-discover datasets in a directory

```bash
python3 olmix.py scan /data/preprocessed/
```

Recursively finds all Megatron `.idx` files, reads token counts, and adds them as domains. Useful when you have many datasets and don't want to list them manually.

Options:
- `--update` — also refresh token counts for already-known domains

---

### `add` — Add a domain (with mixture reuse)

```bash
python3 olmix.py add wiki:/data/wiki
python3 olmix.py add wiki:/data/wiki arxiv:/data/arxiv  # multiple at once
```

By default uses **mixture reuse**: existing domain ratios are preserved, only the new domain's ratio is computed fresh, then everything is renormalized. This avoids a full recompute.

Options:
- `--no-reuse` — force a full recompute instead

---

### `remove` — Remove a domain

```bash
python3 olmix.py remove wiki
python3 olmix.py remove wiki arxiv  # multiple at once
```

Removes the domain and renormalizes remaining ratios.

---

### `compute` — Full recompute of all ratios

```bash
python3 olmix.py compute
python3 olmix.py compute --strategy uniform
python3 olmix.py compute --strategy temperature --temperature 0.5 --refresh-tokens
```

Recomputes ratios for all domains from scratch. Use `--refresh-tokens` to re-read token counts from `.idx` files before computing.

---

### `update` — Mixture reuse update

```bash
python3 olmix.py update
```

Re-reads token counts from disk. If any domain's token count has changed (e.g. you re-preprocessed a dataset), only those domains have their ratios recomputed. Unchanged domains keep their ratios. This is the core mixture reuse mechanism from the paper.

---

### `set-tokens` — Manually set token count

```bash
python3 olmix.py set-tokens web 500000000
```

Useful when your `.idx` files aren't available yet (e.g. preprocessing is still running) but you want to pre-plan your mixing ratios.

---

### `set-weight` — Set a custom weight for a domain

```bash
python3 olmix.py set-weight code 0.3
python3 olmix.py compute --strategy custom
```

Lets you pin specific domains to exact weights. Only active when using `--strategy custom`.

---

### `export` — Output mixing ratios

#### Megatron `--data-path` format (default)

```bash
python3 olmix.py export --format megatron
# --data-path 0.782099 /data/web 0.101824 /data/books 0.057055 /data/code ...
```

Paste this directly into your Megatron training command.

#### Megatron `--data-blend` format (newer Megatron versions)

```bash
python3 olmix.py export --format megatron-blend
```

#### JSON

```bash
python3 olmix.py export --format json -o ratios.json
```

#### SLURM `sbatch` script

```bash
python3 olmix.py export --format sbatch \
  --nodes 4 --gpus-per-node 8 \
  -o train.sh
sbatch train.sh
```

Generates a `train.sh` script with your data paths baked in, ready to submit to a SLURM cluster. Fill in the remaining Megatron arguments (model size, optimizer, etc.) before submitting.

---

### `status` — Show current mixture

```bash
python3 olmix.py status
```

```
────────────────────────────────────────────────────────────
  Config:    mixture.json
  Strategy:  temperature  (temperature=0.7)
  Updated:   2026-04-24T12:37:42
  Domains:   4
────────────────────────────────────────────────────────────
  web                       0.8128  ████████████████████████      500,000,000 tok
  books                     0.1058  ███                           120,000,000 tok
  code                      0.0593  █                              80,000,000 tok
  arxiv                     0.0220                                 40,000,000 tok
────────────────────────────────────────────────────────────
```

---

## Mixing Strategies

| Strategy | Description | When to use |
|---|---|---|
| `temperature` | `weight ∝ tokens^(1/T)` — between proportional and uniform | Default; matches LLaMA/GPT approach |
| `proportional` | `weight ∝ tokens` — sample in proportion to dataset size | When you want the data distribution to reflect corpus composition |
| `uniform` | Equal weight per domain | When all domains should be sampled equally regardless of size |
| `custom` | Explicit per-domain weights | When you have domain expertise about ideal ratios |

**Temperature guide:**
- `T = 1.0` → same as proportional
- `T = 0.7` → slightly flattened (small domains get a boost)
- `T → 0` → approaches uniform

---

## Mixture Reuse

The core efficiency idea from the Olmix paper: when you add, remove, or modify a subset of domains, you don't need to recompute mixing ratios for everything. Only the affected domains are recomputed; unchanged domains keep their existing ratios, which are then renormalized.

In practice during LLM development, dataset sizes change constantly (new data added, quality filters tweaked, domains split or merged). Mixture reuse means each incremental update costs a fraction of a full recompute.

```
# Day 1: initial mix from 5 domains
python3 olmix.py init --domains web:... code:... books:... arxiv:... wiki:...
python3 olmix.py compute

# Day 5: you preprocessed a new domain
python3 olmix.py add legal:/data/legal   # only 'legal' is recomputed

# Day 10: you re-filtered the web data (larger now)
python3 olmix.py update   # only 'web' ratio is recomputed, rest preserved
```

---

## Working with Megatron Datasets

Megatron-LM datasets consist of `.bin` / `.idx` file pairs created with `preprocess_data.py`. Pass the path prefix (without extension) to olmix:

```bash
# If your dataset files are:
#   /data/web_text_document.bin
#   /data/web_text_document.idx
# Use this prefix:
python3 olmix.py add web:/data/web_text_document
```

olmix reads the `.idx` file to get an exact token count. If the `.idx` file uses an unrecognized format, it falls back to estimating from `.bin` file size.

---

## Example: Full Cluster Workflow

```bash
# 1. Preprocess all your domains with Megatron's preprocess_data.py
#    (produces .bin/.idx pairs)

# 2. Auto-discover all datasets
python3 olmix.py init --strategy temperature --temperature 0.7
python3 olmix.py scan /data/preprocessed/

# 3. Review
python3 olmix.py status

# 4. Optionally override a domain weight
python3 olmix.py set-weight code 0.15
python3 olmix.py compute --strategy custom

# 5. Generate SLURM script
python3 olmix.py export --format sbatch --nodes 16 --gpus-per-node 8 -o train.sh

# 6. Edit train.sh to fill in model arch args, then submit
sbatch train.sh

# 7. Later: new dataset added, update cheaply
python3 olmix.py add math:/data/math
python3 olmix.py export --format megatron
```

---

## Config File Format

`mixture.json` is a plain JSON file — easy to version control or share with collaborators:

```json
{
  "strategy": "temperature",
  "temperature": 0.7,
  "domains": {
    "web":   { "path": "/data/web",   "tokens": 500000000, "weight": null },
    "code":  { "path": "/data/code",  "tokens":  80000000, "weight": null }
  },
  "ratios": {
    "web":  0.8128,
    "code": 0.1872
  },
  "updated_at": "2026-04-24T12:37:42"
}
```

---

## Reference

Based on: **Olmix: Data Mixing Framework for Language Models** — [arxiv.org/abs/2602.12237](https://arxiv.org/abs/2602.12237)

Key findings from the paper:
- Mixture reuse achieves comparable performance to full recomputation with **74% less compute**
- Proper mixing improves downstream task performance by **11.6%** over no-mixing baselines
