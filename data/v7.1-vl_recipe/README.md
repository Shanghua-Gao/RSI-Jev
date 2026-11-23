# v7.1-VL recipe

v7.1-VL 4B is v7.0-VL's recipe on a larger corpus, with one change to the model: the early-exit
heads normalise their queries and keys (aux QK-norm, below). It is one fine-tune of
`Qwen/Qwen3.5-4B` (the Instruct model), 31,312 steps, one epoch, seed 17, on 4x H200 with DDP.
No average and no second stage: the checkpoint the fit writes is the one the release packages.

What is the same as v7.0-VL ([`../v7.0-vl_recipe/`](../v7.0-vl_recipe/README.md)): option echo,
prefix-bidirectional attention, own-token option pooling, exits at layers 12, 16, 20 and 32
(the auxiliary heads detached from the tower, total weight 0.9; the layer-12 head is not
shipped), retention KL (0.5, top-64, last 1,024 tokens, 4 rows per step), confidence-rank loss
(1.0), per-row option-permutation KL (2.0) on text rows, learning rates and schedules.

What changed:

- **Aux QK-norm** (`RSIJEV_AUX_QKNORM=1`). In the early-exit heads' option cross-attention the
  per-head queries and keys are RMS-normalised and the scores scaled by a learned temperature
  `tau = 30 * sigmoid(qk_t)`, one per head, so no score exceeds 30 in magnitude. `qk_t` starts at
  `tau = sqrt(head_dim)`. The main head at layer 32 is unchanged. Without it, the auxiliary heads'
  attention logits could grow until their gradients overflowed; with it, that cannot happen.
- **AUXNAN guard** (`RSIJEV_AUXNAN_GUARD=1`). A step whose auxiliary-head gradient norm overflows
  or is not finite skips the auxiliary update and resets the auxiliary heads' AdamW state; the
  run stops if that happens on more than a quarter of the last 200 steps. In this run it never
  fired.
- **Sharded post-fit evaluation** (`fit_extra.eval_shard`): every rank scores a slice of the
  post-fit evaluation, bitwise equal to rank 0 alone. It does not change the checkpoint.
- **The corpus**: the data loop's sixteenth round, 1,592 sources (v7.0-VL: 977). One epoch is
  2,003,935 rows drawn from 5,422,872 (49% image questions); the rest are on the drop list.
- **The retention pool**: 18,265 rows used (of 20,525 built). It keeps the earlier rounds' trace
  rows whose question is still in this round's training split with the same text, and adds
  longest-first rows from 139,802 new greedy traces of `Qwen/Qwen3.5-4B`, made with the v7.0
  tools (`train/v7.0/retention/`) and the same filters.

The training rows are not published; the spec keeps every setting and the source names, with
directories replaced by placeholders.

| spec | what | compute |
|---|---|---|
| `train.json` | the 4-GPU DDP fit | 4x H200, 111,835 s (31.1 h) train time |

## Code (`train/v7.1/`)

`train/v7.1/` holds only the files that differ from `train/v7.0/`: `rsijev/arch.py` (aux
QK-norm), `rsijev/fit.py` (aux QK-norm logging and resume, AUXNAN guard, `eval_shard`),
`scripts/run_arm_lib.py` (sharded post-fit evaluation) and `SERVE_ENV`. Every other file the run
used is byte-identical to the one in `train/v7.0/`; `SOURCES.sha256` lists original and vendored
hashes. Build the tree once:

```bash
rm -rf build/v7.1 && mkdir -p build && cp -r train/v7.0 build/v7.1 && cp -r train/v7.1/. build/v7.1/
```

The run also put a training-speed hook on `PYTHONPATH` that is not vendored: one batched
prefix-bidirectional attention call per layer (flash kernels), Triton causal convolution, fixed
linear-attention kernel configurations and a cache of the retention rows' encodings. Each was
checked against the plain path on its first call; they change rounding, not the method. Without
them the code above runs the plain path and is slower.

## Environment

As v7.0-VL: Python 3.11, torch 2.7.1+cu128, transformers 5.17.0, flash-linear-attention /
fla-core 0.5.2, safetensors 0.8.0, tokenizers 0.23.2, datasets 4.1.1, numpy 2.4.6,
huggingface_hub 1.32.0, pillow 12.3.0, torchvision 0.22.1+cu128.

```bash
export RSIJEV_OPTION_POOL_OWN_TOKENS=1   # the option readout pools only the option's own tokens
export RSIJEV_AUX_QKNORM=1               # aux QK-norm, trained in from step 0
export RSIJEV_AUXNAN_GUARD=1             # window 200, rate 0.25 (defaults)
# RSIJEV_OPTION_ECHO and RSIJEV_PREFIX_BIDIR default to 1 in this code. Serving sets all three (SERVE_ENV).
export PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
```

## Commands

`D` is one data directory. Fill the placeholders in `train.json` first (`<corpus_dir>`,
`<save_dir>`, `<step_ckpt_dir>`, `<train_drop_file>`, `<retention_pool>`, `<vision_root>`).
Build the retention pool with `train/v7.0/retention/` as in v7.0-VL's recipe.

```bash
T=build/v7.1
export PYTHONPATH=$PWD/$T/smokefix RSIJEV_OPTION_POOL_OWN_TOKENS=1 RSIJEV_AUX_QKNORM=1 RSIJEV_AUXNAN_GUARD=1
export RSIJEV_EVAL_SUITE=D/eval_suite_v3 RSIJEV_EVAL_FINAL=D/eval_final_v3 RSIJEV_KG=D/eval_kg_v1_1 RSIJEV_CONTROL_CACHE=D/cache
A="--runner $T/scripts/run_arm_isolated.py --code-dir $T --spec data/v7.1-vl_recipe/train.json \
   --name v7.1-vl-4b --out D/runs --model Qwen/Qwen3.5-4B --corpus D/corpus"
python $T/ddp_arm.py --check --world 4 $A
torchrun --standalone --nproc_per_node 4 $T/ddp_arm.py $A
```

Step checkpoints every 3,000 steps (and every 60 minutes) allow a resume. The fit writes
`tower.safetensors`, `scorer.safetensors`, `aux_scorers.safetensors` (with `qk_t`) and
`meta.json` to `save_dir`. Final step loss 1.3551.

The package keeps the heads at 16, 20 and 32, sets `serve_env` to option echo,
prefix-bidirectional attention and aux QK-norm, and carries the calibration and thresholds fitted
on the development sets (`versions/v7.1-vl.md` §2).
