# v7.1-VL recipe

v7.1-VL 4B is v7.0-VL's recipe on a larger corpus, with one change to the model and two added
training signals. It is one fine-tune of `Qwen/Qwen3.5-4B` (the Instruct model), 89,433 steps,
one epoch, seed 17, on 4x H200 with DDP. No average and no second stage: the checkpoint the fit
writes is the one the release packages. v7.1-VL 3B is that checkpoint cut at layer 20, with no
retraining.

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
  attention scores could grow until their gradients overflowed.
- **A masked-token warm-up stage before the fit** (`RSIJEV_MSTG_*`). 1,000 steps of 32 text
  training rows each: 20% of the tokens before the second option copy are replaced by token id
  248061 (and the same tokens in the second copy), and each is predicted from the position before
  it through the token embeddings, with the prefix-bidirectional attention on. The tower's layers
  train at half the base learning rate (warm-up, then cosine) with their own optimiser; the fit
  then starts from these weights with its own optimiser and data order.
- **A deranged-definition stream** (`RSIJEV_RSW=1`, `rsijev/rsw.py`). Training questions whose
  options carry distinct written definitions are repeated with the definitions permuted among the
  option names; the right answer follows the definition, not the name. about 334,000 such rows over the
  fit (3.7346 per step), weighted like ordinary rows. Definitions for six families that had none
  are in `rsijev/rsw_defs.json`; the stream skips the option sets of evaluation families.
- **Repeated image rows** (`fit_extra.train_repeat_file`): 410,042 image questions appear twice.
- **AUXNAN guard** (`RSIJEV_AUXNAN_GUARD=1`) and **sharded post-fit evaluation**
  (`fit_extra.eval_shard`). The guard never fired in this run; the sharded evaluation does not
  change the checkpoint.
- **The corpus**: the data loop's thirty-third round, 1,747 sources (v7.0-VL: 977) with 386 image
  roots. One epoch is 5,723,697 rows: 5,313,655 drawn from a 7,178,744-row corpus plus the
  repeated image rows.
- **The retention pool**: 52,168 rows. It keeps the earlier rounds' trace rows whose question is
  still in this round's training split with the same text, and tops up from greedy traces of
  `Qwen/Qwen3.5-4B` made with the v7.0 tools (`train/v7.0/retention/`) and the same filters.

The training rows are not published; the spec keeps every setting and the source names, with
directories replaced by placeholders.

| spec | what | compute |
|---|---|---|
| `train.json` | the 4-GPU DDP fit, with the warm-up stage at its start | 4x H200, about 60 h in two jobs: the first stopped at its 48-hour limit at step 73,588, the second resumed from that step checkpoint |

## Code (`train/v7.1/`)

`train/v7.1/` holds only the files that differ from `train/v7.0/`: `rsijev/arch.py` (aux QK-norm,
log-only diagnostics, an alternative attention mode this run left off), `rsijev/fit.py` (warm-up
stage, deranged-definition stream, repeat file, AUXNAN guard, `eval_shard`, and `JI_RANKBAL`, which
deals each step's rows to the four GPUs by length so they finish together; it changes which GPU
reads a row, not which rows a step trains on), `rsijev/rsw.py` and
`rsijev/rsw_defs.json` (the stream), `scripts/run_arm_lib.py` (sharded post-fit evaluation) and
`SERVE_ENV`. Every other file the run used is byte-identical to the one in `train/v7.0/`;
`SOURCES.sha256` lists original and vendored hashes. Build the tree once:

```bash
rm -rf build/v7.1 && mkdir -p build && cp -r train/v7.0 build/v7.1 && cp -r train/v7.1/. build/v7.1/
```

The run also put a training-speed hook on `PYTHONPATH` that is not vendored: batched and flash
prefix-bidirectional attention, sequence packing, Triton causal convolution, fixed
linear-attention kernel configurations and a cache of the retention rows' encodings. They change
rounding, not the method. Without them the code above runs the plain path and is slower.

## Environment

As v7.0-VL: Python 3.11, torch 2.7.1+cu128, transformers 5.17.0, flash-linear-attention /
fla-core 0.5.2, safetensors 0.8.0, tokenizers 0.23.2, datasets 4.1.1, numpy 2.4.6,
huggingface_hub 1.32.0, pillow 12.3.0, torchvision 0.22.1+cu128.

```bash
export RSIJEV_OPTION_POOL_OWN_TOKENS=1   # the option readout pools only the option's own tokens
export RSIJEV_AUX_QKNORM=1               # aux QK-norm, trained in from step 0
export RSIJEV_AUXNAN_GUARD=1             # window 200, rate 0.25 (defaults)
export RSIJEV_MSTG_STEPS=1000 RSIJEV_MSTG_ROWS=32 RSIJEV_MSTG_P=0.2 RSIJEV_MSTG_LRX=0.5 \
       RSIJEV_MSTG_MASK=248061 RSIJEV_MSTG_MAXLEN=2048 RSIJEV_MSTG_TOK=16384   # warm-up stage
export RSIJEV_RSW=1 RSIJEV_RSW_DEFS=1 RSIJEV_RSW_PER_STEP=3.7346                  # deranged-definition stream
# RSIJEV_OPTION_ECHO and RSIJEV_PREFIX_BIDIR default to 1 in this code. Serving sets them and RSIJEV_AUX_QKNORM (SERVE_ENV).
export JI_RANKBAL=1                      # length-balanced rows per GPU
export PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
```

## Commands

`D` is one data directory. Fill the placeholders in `train.json` first (`<corpus_dir>`,
`<save_dir>`, `<step_ckpt_dir>`, `<train_drop_file>`, `<train_repeat_file>`, `<retention_pool>`,
`<vision_root>`). Build the retention pool with `train/v7.0/retention/` as in v7.0-VL's recipe.

```bash
T=build/v7.1
export PYTHONPATH=$PWD/$T/smokefix   # plus the environment above
export RSIJEV_EVAL_SUITE=D/eval_suite_v3 RSIJEV_EVAL_FINAL=D/eval_final_v3 RSIJEV_KG=D/eval_kg_v1_1 RSIJEV_CONTROL_CACHE=D/cache
A="--runner $T/scripts/run_arm_isolated.py --code-dir $T --spec data/v7.1-vl_recipe/train.json \
   --name v7.1-vl-4b --out D/runs --model Qwen/Qwen3.5-4B --corpus D/corpus"
python $T/ddp_arm.py --check --world 4 $A
torchrun --standalone --nproc_per_node 4 $T/ddp_arm.py $A
```

Step checkpoints every 3,000 steps (and every 60 minutes) allow a resume; the warm-up stage runs
only on a fresh start. The fit writes `tower.safetensors`, `scorer.safetensors`,
`aux_scorers.safetensors` (with `qk_t`) and `meta.json` to `save_dir`. Final step loss 0.447.

The 4B package keeps the heads at 16, 20 and 32; the 3B keeps layers 1–20, the layer-20 head as
its main head and the layer-16 head. Both set `serve_env` to option echo, prefix-bidirectional
attention and aux QK-norm and carry the calibration and thresholds fitted on the development sets
(`versions/v7.1-vl.md` §2).
