"""One arm against preloaded state. Used by the persistent worker.

Everything expensive -- weights, tokenizer, corpus, both evaluation targets --
is passed in already loaded, so an arm costs only its own compute. The control
is measured in the SAME call as the candidate, on the same weights, and both
rows are returned together.
"""
from __future__ import annotations

import math
import copy
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rsijev.arch import ArchConfig, DecisionModel, LogprobReadout, hidden_state_layer  # noqa: E402
from rsijev.contract import Prediction                                 # noqa: E402
from rsijev.encode import EncodeConfig, collate, encode_question, iter_questions  # noqa: E402
from rsijev.evaluate import as_record, eval_precision, predict, score_predictions  # noqa: E402
from rsijev.fit import FitConfig, fit                                  # noqa: E402
from rsijev.train import RLConfig, assert_r0_gate, seed_everything     # noqa: E402


EVAL_SHARD_OK = True     # sharded eval: fit.py checks this before training when fit_extra.eval_shard is set


def _eval_shard_world(cfg) -> tuple:
    """(rank, world) of the post-train eval. (0, 1) = rank 0 alone, the historical path (also: no eval_shard, no ddp)."""
    fe = cfg["fit_extra"] or {}
    if not (fe.get("ddp") and fe.get("eval_shard")):
        return 0, 1
    import torch.distributed as dist
    if not (dist.is_available() and dist.is_initialized()):
        return 0, 1
    return dist.get_rank(), dist.get_world_size()


def _shard_predict(rank: int, world: int):
    """predict() over `world` ranks, bitwise equal to predict() on rank 0 alone; ranks > 0 get None."""
    def run(model, tok, cases, enc, *, max_options, batch_size, eval_dtype, fast, prefix_cache, token_budget, max_rows,
            stats, **kw):
        import dataclasses, hashlib
        import torch.distributed as dist
        from rsijev.evaluate import _pack, _tower_is_fp32
        call = dict(max_options=max_options, batch_size=batch_size, eval_dtype=eval_dtype, fast=fast,
                    prefix_cache=prefix_cache, token_budget=token_budget, max_rows=max_rows, **kw)
        fp32 = (eval_dtype == torch.float32) if eval_dtype is not None else _tower_is_fp32(model)
        use_fast = fast is True or (fast == "auto" and fp32)
        if use_fast and prefix_cache:
            if rank == 0:
                print("    eval_shard: prefix_cache fast path is not sharded; rank 0 alone", flush=True)
                return predict(model, tok, cases, enc, stats=stats, **call)
            return None
        pairs = list(iter_questions(cases))
        n = len(pairs)
        if use_fast:
            mine = [len(encode_question(tok, pairs[i][0].state, pairs[i][1], enc)["input_ids"]) for i in range(rank, n, world)]
            got = [None] * world
            dist.all_gather_object(got, mine)
            lens = [0] * n
            for r in range(world):
                lens[r::world] = got[r]
            order = sorted(range(n), key=lambda i: -lens[i])
            plan = [[u[2] for u in b] for b in _pack([(1, lens[i], i) for i in order],
                                                     max_rows=max_rows or 4 * batch_size,
                                                     token_budget=token_budget or batch_size * enc.max_length)]
            cost = [len(b) * max(lens[i] for i in b) for b in plan]
        else:
            plan = [list(range(i, min(i + batch_size, n))) for i in range(0, n, batch_size)]
            cost = [len(b) for b in plan]
        tot, acc, cut = sum(cost), 0, [0]
        for k, c in enumerate(cost):          # contiguous runs of whole batches, balanced by padded tokens (fast) / rows (legacy)
            acc += c
            while len(cut) < world and acc * world >= tot * len(cut):
                cut.append(k + 1)
        cut += [len(plan)] * (world + 1 - len(cut))
        shard = [sorted(i for b in plan[cut[r]:cut[r + 1]] for i in b) for r in range(world)]

        def sig(idx):
            h = hashlib.sha256()
            for i in idx:
                h.update(f"{i}\x1f{pairs[i][0].case_id}\x1f{pairs[i][1].key}\x1e".encode())
            return h.hexdigest()[:16]
        groups = []                            # this rank's questions, in original order, regrouped into cases
        for i in shard[rank]:
            c, q = pairs[i]
            if groups and groups[-1][0] is c and groups[-1][2] == i - 1:
                groups[-1][1].append(q); groups[-1][2] = i
            else:
                groups.append([c, [q], i])
        sub = [c if len(qs) == len(c.questions) else dataclasses.replace(c, questions=tuple(qs)) for c, qs, _ in groups]
        st = {}
        out = predict(model, tok, sub, enc, stats=st, **call)
        msg = (sig(shard[rank]), st.get("eval_path"), st.get("n_batches"), [p.probs for _, _, p in out])
        g = [None] * world if rank == 0 else None
        dist.gather_object(msg, g, dst=0)
        if rank:
            return None
        probs = [None] * n
        for r in range(world):
            s_, path_, nb_, p_ = g[r]
            want_nb = cut[r + 1] - cut[r]
            if (s_ != sig(shard[r]) or len(p_) != len(shard[r]) or path_ != ("fast" if use_fast else "legacy")
                    or (use_fast and nb_ != want_nb)):
                raise RuntimeError(f"eval_shard: rank {r} shard mismatch (sig {s_} vs {sig(shard[r])}, rows {len(p_)} vs "
                                   f"{len(shard[r])}, path {path_}, batches {nb_} vs {want_nb})")
            for i, p in zip(shard[r], p_):
                probs[i] = p
        if stats is not None:
            stats["eval_path"] = "fast" if use_fast else "legacy"
        print(f"    eval_shard: {n} questions, {len(plan)} batches over {world} ranks "
              f"(rows per rank {[len(s) for s in shard]})", flush=True)
        return [(c, q, Prediction(tuple(p))) for (c, q), p in zip(pairs, probs)]
    return run

def text_hidden_size(lm) -> int:
    """`AutoConfig` returns the multimodal wrapper (which has `.text_config`);
    `AutoModelForCausalLM` returns the text model, whose config IS the text
    config and has no such attribute. Handle both rather than guessing."""
    cfg = lm.config
    inner = getattr(cfg, "text_config", None)
    if inner is None and hasattr(cfg, "get_text_config"):
        inner = cfg.get_text_config()
    return (inner or cfg).hidden_size


DEFAULTS = dict(readout="option_xattn", objective="soft_ce", steps=1500,
                batch_size=16, eval_batch_size=32, max_options=80,
                lr_head=1e-3, lr_base=5e-6, diag_only=False, logit_cap=None, head_input_norm=False, label_smoothing=0.0, head_weight_decay=0.0, base_schedule="cosine", head_schedule="constant", seed=17, readout_layer=-1,
                option_pool="mean", layout="state_first", freeze_base=True,
                sources="", keep_last_k=3, residual=False, prior_kl=0.0,
                freeze_embeddings=True, grad_checkpointing=True,
                eval_dtype="native", repeat_eval=None,
                option_order="canonical", eval_option_orders=None,
                # Passthrough for fields an arm adds to ArchConfig / FitConfig in
                # its own arch.py / fit.py. This file is protected (it holds the
                # evaluation path), so a new knob reaches the model through these
                # dicts instead of through an edit here.
                arch_extra={}, fit_extra={},
                # RLConfig fields (group, sigma_start, sigma_end, reward). The SAME
                # config drives both the R0 gate and training, so a gate pass is a
                # statement about the RL setup that actually trains.
                rl_extra={},
                # Floor on trainable tower parameters when freeze_base=False. It
                # catches a copy that silently kept requires_grad=False. An arm
                # that deliberately trains less (adapters, frozen lower layers)
                # lowers it explicitly; the tower-moved check still applies.
                min_trainable_tower=100_000_000,
                # Write a release checkpoint here after training, before evaluation,
                # so the checkpoint is exactly the model the records score.
                save_dir=None,
                # Evaluation speed (rsijev.evaluate._predict_fast): length-sorted
                # batches. "auto" takes it when the tower evaluates in fp32 (rc-B,
                # whole v2 suite: 2 argmax flips in 20,919, max |dp| 2.3e-3,
                # |d suite_mean| <= 8e-5, 1.7x); a bf16 pass keeps the historical
                # batching. true forces it, false never takes it. Records carry
                # eval_path. The prefix cache stays off: it failed its self-check.
                eval_fast="auto", eval_prefix_cache=False, eval_token_budget=None,
                eval_max_rows=None, eval_compile=False,
                # Pipeline check: score only the first N questions of every target.
                # Records carry smoke=N and must never be compared with a real arm.
                eval_smoke=None,
                # Reuse a zero-shot control computed earlier with the same model,
                # kernel stack, GPU, encoder, batch size, target contents and order.
                control_cache=True)


# "bfloat16" means the model's NATIVE precision, not a cast: Qwen3.5 loads its
# parameters in bf16 but keeps rotary inv_freq buffers in fp32, and casting the
# whole module to bf16 would compute positions from bf16 frequencies -- a numeric
# path no training step and no earlier result ever used. None = no cast at all.
DTYPES = {"native": None, "float32": torch.float32}
# "bfloat16" is accepted as an alias for "native" and recorded as "native": the
# model is never uniformly bf16 -- its rotary buffers stay fp32 in both legs --
# so a record must not claim that it was.
ALIASES = {"bfloat16": "native"}


def zero_shot(lm, tok, cases, name, enc, *, device, batch_size, max_options, eval_dtype=None,
              cache_dir=None, cache_key_extra=None):
    """The zero-shot control, from the on-disk cache when an identical one exists.

    The control depends only on the base weights, the kernel stack, the GPU, the
    encoder, the batch composition and the target's contents -- never on the arm.
    Recomputing it in every arm cost minutes per arm for a number that cannot
    change. A hit returns the stored per-question probabilities, which are what
    the same code produced, and the report is rescored from them here, so a hit
    and a miss yield identical records. Anything that could move a probability
    is in the key, including the source of the code that computes it.
    """
    key = None
    if cache_dir is not None:
        key = control_cache_key(lm, tok, cases, name, enc, batch_size=batch_size,
                                max_options=max_options, eval_dtype=eval_dtype,
                                extra=cache_key_extra)
        hit = _control_cache_load(cache_dir, key, cases)
        if hit is not None:
            print(f"    control {name}: cache hit {key[:12]}", flush=True)
            return score_predictions(hit, target=name, split="test"), hit
    with eval_precision(lm, eval_dtype):
        rep, preds = _zero_shot(lm, tok, cases, name, enc, device=device,
                                batch_size=batch_size, max_options=max_options)
    if key is not None:
        _control_cache_store(cache_dir, key, preds)
    return rep, preds


CONTROL_CACHE_DIR = Path(os.environ.get(
    "RSIJEV_CONTROL_CACHE",
    "<cache_root>/zero_shot_control"))


def _cases_digest(cases) -> str:
    import hashlib
    import json as _json
    h = hashlib.sha256()
    for c in cases:
        h.update(_json.dumps({"id": c.case_id, "state": c.state, "gold": c.gold,
                              "q": [[q.key, q.mode, q.instructions, list(q.options), q.criteria]
                                    for q in c.questions]},
                             sort_keys=True).encode())
    return h.hexdigest()


def control_cache_key(lm, tok, cases, name, enc, *, batch_size, max_options, eval_dtype,
                      extra=None) -> str:
    import dataclasses
    import hashlib
    import inspect
    import json as _json
    import transformers
    import rsijev.encode as _enc
    src = hashlib.sha256()
    for obj in (LogprobReadout, _zero_shot, _enc):
        src.update(inspect.getsource(obj).encode())
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
    fields = {"model": getattr(lm.config, "_name_or_path", None),
              "model_commit": getattr(lm.config, "_commit_hash", None),
              "weights": _weights_fingerprint(lm),
              "kernel": LINEAR_ATTN_KERNEL, "transformers": transformers.__version__,
              "gpu": gpu, "target": name, "cases": _cases_digest(cases),
              "enc": dataclasses.asdict(enc), "batch_size": batch_size,
              "max_options": max_options, "eval_dtype": str(eval_dtype),
              "code": src.hexdigest(), "extra": extra}
    return hashlib.sha256(_json.dumps(fields, sort_keys=True, default=str).encode()).hexdigest()


def _weights_fingerprint(lm) -> str:
    """The resident model's bits, cheaply: the evaluator's own checksum."""
    import hashlib
    from rsijev.evaluate import _bitwise_checksum
    return hashlib.sha256(repr(_bitwise_checksum(lm)).encode()).hexdigest()


def _control_cache_load(cache_dir, key, cases):
    import json as _json
    p = Path(cache_dir) / f"{key}.json"
    try:
        rows = _json.loads(p.read_text())["probs"]
    except Exception:
        return None
    pairs = list(iter_questions(cases))
    if len(rows) != len(pairs) or any(len(r) != len(q.options) for r, (_, q) in zip(rows, pairs)):
        return None
    return [(c, q, Prediction(tuple(r))) for r, (c, q) in zip(rows, pairs)]


def _control_cache_store(cache_dir, key, preds) -> None:
    import json as _json
    try:
        d = Path(cache_dir)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f"{key}.json.tmp{os.getpid()}"
        tmp.write_text(_json.dumps({"probs": [list(p.probs) for _, _, p in preds]}))
        tmp.replace(d / f"{key}.json")
    except OSError as e:
        print(f"    control cache not written ({e})", flush=True)


def smoke_targets(targets: dict, n: int) -> dict:
    """The first n questions of every target, as whole Case objects (a case
    cut mid-way keeps only its first questions and their gold)."""
    import dataclasses
    out = {}
    for tname, cases in targets.items():
        kept, left = [], n
        for c in cases:
            if left <= 0:
                break
            qs = c.questions[:left]
            kept.append(c if len(qs) == len(c.questions) else dataclasses.replace(
                c, questions=qs, gold={q.key: c.gold[q.key] for q in qs}))
            left -= len(qs)
        out[tname] = kept
    return out


@torch.no_grad()
def _zero_shot(lm, tok, cases, name, enc, *, device, batch_size, max_options):
    ro = LogprobReadout(lm)
    pairs = list(iter_questions(cases))
    preds = []
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i + batch_size]
        batch = collate(tok, [encode_question(tok, c.state, q, enc) for c, q in chunk],
                        max_options=max_options, device=device)
        ids = torch.zeros((len(chunk), max_options), dtype=torch.long, device=device)
        for r, (_, q) in enumerate(chunk):
            t = LogprobReadout.option_token_ids(tok, q.options)
            ids[r, :len(t)] = torch.tensor(t, device=device)
        probs = torch.softmax(ro(input_ids=batch["input_ids"],
                                 attention_mask=batch["attention_mask"],
                                 decision_index=batch["decision_index"],
                                 option_token_ids=ids,
                                 option_mask=batch["option_mask"]).float(), dim=-1)
        for r, (c, q) in enumerate(chunk):
            preds.append((c, q, Prediction(tuple(probs[r, :len(q.options)].tolist()))))
    return score_predictions(preds, target=name, split="test"), preds


def item_rows(preds, *, target, role, eval_dtype, option_order="canonical"):
    """Per-question record: enough to find near-ties and to re-score offline.
    `top2_logit_gap` is log(p1/p2) = z1 - z2, recoverable exactly from the
    probabilities, and is the quantity a one-ulp shift competes with."""
    import math
    from rsijev.contract import gold_label
    out = []
    for c, q, p in preds:
        pr = list(p.probs)
        top = sorted(range(len(pr)), key=pr.__getitem__, reverse=True)
        gap = (math.log(max(pr[top[0]], 1e-30)) - math.log(max(pr[top[1]], 1e-30))
               if len(top) > 1 else float("inf"))
        out.append({"target": target, "role": role, "eval_dtype": eval_dtype,
                    "option_order": option_order,
                    "case_id": c.case_id, "key": q.key, "mode": q.mode,
                    "probs": [round(x, 7) for x in pr],
                    "pred": q.options[top[0]], "gold": gold_label(q, c.gold[q.key]),
                    "top2_logit_gap": gap})
    return out


# Probability units. Calibrated on a stub with a real final norm: a correct base
# term reads exactly 0; a wrong lm_head reads 0.97; a correction head that was NOT
# zero-initialised reads 9.7e-3. An earlier 1e-2 let that last case through. The
# two paths run the same computation, so only bf16 kernel-path noise separates
# them on the real weights, which is far below 1e-3.
RESIDUAL_TOL = 1e-3


@torch.no_grad()
def residual_init_gap(model, lm, tok, cases, enc, *, device, max_options, n=128, bs=16) -> float:
    """Max |p_residual_at_init - p_zero_shot| over n real questions."""
    ro = LogprobReadout(lm)
    pairs = list(iter_questions(cases))[:n]
    worst = 0.0
    model.eval()
    for i in range(0, len(pairs), bs):
        chunk = pairs[i:i + bs]
        batch = collate(tok, [encode_question(tok, c.state, q, enc) for c, q in chunk],
                        max_options=max_options, device=device)
        p_res = torch.softmax(model(**batch).float(), dim=-1)
        p_ctl = torch.softmax(ro(input_ids=batch["input_ids"],
                                 attention_mask=batch["attention_mask"],
                                 decision_index=batch["decision_index"],
                                 option_token_ids=batch["option_token_ids"],
                                 option_mask=batch["option_mask"]).float(), dim=-1)
        mask = batch["option_mask"]
        worst = max(worst, float((p_res - p_ctl).abs().masked_fill(~mask, 0).max()))
    model.train()
    return worst


# Which gated-delta-net implementation the tower runs: the fla Triton kernels
# or transformers' reference PyTorch fallback. They differ numerically, so
# records from the two must never be mixed within one comparison.
try:
    import fla  # noqa: F401
    LINEAR_ATTN_KERNEL = "fla-" + getattr(fla, "__version__", "?")
except Exception:   # ImportError, or Triton finding no GPU driver
    LINEAR_ATTN_KERNEL = "torch-reference"
import torch as _torch
LINEAR_ATTN_KERNEL += f"/torch-{_torch.__version__}"
try:
    import causal_conv1d as _cc1d  # noqa: F401
    LINEAR_ATTN_KERNEL += "/causal_conv1d-" + getattr(_cc1d, "__version__", "?")
except Exception:   # not installed: transformers' F.conv1d reference path
    pass


def save_release(model, lm, cfg: dict, out: Path, *, tapped, train_seconds, history,
                 n_train_cases) -> None:
    """A loadable checkpoint: tuned tower weights (fp32, the precision they were
    evaluated in) minus the embedding, which is frozen and identical to the base
    model's; the trained scorer; and meta.json with everything needed to rebuild
    the model on top of the public base weights (scripts/load_release.py)."""
    import json as _json
    from safetensors.torch import save_file
    from rsijev.evaluate import CODE_VERSION
    out.mkdir(parents=True, exist_ok=True)
    tower = {k: v.detach().float().contiguous().cpu()
             for k, v in model.tower.state_dict().items() if "embed_tokens" not in k}
    save_file(tower, str(out / "tower.safetensors"))
    save_file({k: v.detach().float().contiguous().cpu()
               for k, v in model.scorer.state_dict().items()}, str(out / "scorer.safetensors"))
    meta = {
        "base_model": getattr(lm.config, "_name_or_path", None),
        "spec": {k: v for k, v in cfg.items() if k != "save_dir"},
        "tapped_layer": tapped[0], "tapped_layer_type": tapped[1],
        "linear_attn_kernel": LINEAR_ATTN_KERNEL, "code_version": CODE_VERSION,
        "train_seconds": train_seconds, "n_train_cases": n_train_cases,
        "final_loss": history[-1]["loss"] if history else None,
        "tower_keys": len(tower), "excluded": ["embed_tokens (frozen; taken from base_model)"],
    }
    (out / "meta.json").write_text(_json.dumps(meta, indent=2) + "\n")
    print(f"    saved release checkpoint -> {out} ({len(tower)} tower tensors)", flush=True)


# Targets scored in every option order and against the zero-shot control. Every
# other target (the eval suite, rsijev/suite.py, the knowledge guard kg_v1 and the
# final set "final.<benchmark>") is scored canonical-only and without a control,
# which keeps a 12-benchmark eval near 20 min per arm. mmlu_pro_1k (DI test rows,
# KB-25) is no longer a target (A77, evaluator tree rebuild 2026-10-08).
FULL_EVAL_TARGETS = {"typed_decisions", "in_distribution"}


def _scored(tname: str, order: str) -> bool:
    return tname in FULL_EVAL_TARGETS or order == "canonical"


def run_arm(*, lm, tok, targets, corpus, device, spec, name, items_path=None):
    cfg = {**DEFAULTS, **spec}
    # Training presents options in `option_order`; evaluation may score the SAME
    # trained head under several presentations. The diagnostic that matters: a
    # head trained canonical and scored reversed tells position from content,
    # read in canonical space after unpermute_logits.
    enc = EncodeConfig(layout=cfg["layout"], option_pool=cfg["option_pool"],
                       option_order=cfg["option_order"])
    eval_orders = list(cfg["eval_option_orders"] or ["canonical"])
    encs = {o: EncodeConfig(layout=cfg["layout"], option_pool=cfg["option_pool"],
                            option_order=o) for o in eval_orders}

    # An RL objective may not be read before it reproduces a known truth.
    rl_cfg = RLConfig(**dict(cfg["rl_extra"] or {}))
    if str(cfg["objective"]).startswith("rlcd"):
        assert_r0_gate(cfg["objective"], rl=rl_cfg)

    wanted = set(cfg["sources"].split(",")) if cfg["sources"] else set(corpus)
    pool = [c for k, v in corpus.items() if k in wanted for c in v]
    # In-distribution holdout: 1 case in 10, chosen by a hash of its id so every
    # arm and every seed holds out the SAME cases. Without it an arm that loses
    # to the zero-shot control is ambiguous -- a broken pipeline and a head that
    # fits its training sources but does not transfer look identical on the two
    # out-of-distribution targets. This separates them.
    import hashlib
    def held(c):
        return int(hashlib.sha256(c.case_id.encode()).hexdigest(), 16) % 10 == 0
    train_cases = [c for c in pool if not held(c)]
    holdout = [c for c in pool if held(c)]
    # diag_only: a training-stability diagnostic scores the in-distribution
    # holdout alone, so no test target can steer a fix chosen from it.
    targets = {"in_distribution": holdout, **({} if cfg["diag_only"] else targets)}
    if cfg["eval_smoke"]:
        targets = smoke_targets(targets, int(cfg["eval_smoke"]))
        print(f"    SMOKE: first {int(cfg['eval_smoke'])} questions per target", flush=True)
    ctrl_cache = CONTROL_CACHE_DIR if cfg["control_cache"] else None

    eval_dtypes = [ALIASES.get(d, d) for d in (cfg["repeat_eval"] or [cfg["eval_dtype"]])]
    for d in eval_dtypes:
        if d not in DTYPES:
            raise ValueError(f"eval dtype {d!r} not in {sorted(DTYPES)}")
    items: list[dict] = []
    records = []
    for d, o in [(d, o) for d in eval_dtypes for o in eval_orders]:
        for tname, cases in targets.items():
            if tname not in FULL_EVAL_TARGETS:
                continue
            t_c = time.perf_counter()
            rep, preds = zero_shot(lm, tok, cases, tname, encs[o], device=device,
                                   batch_size=cfg["eval_batch_size"],
                                   max_options=cfg["max_options"], eval_dtype=DTYPES[d],
                                   cache_dir=ctrl_cache)
            print(f"    control {tname} [{d}/{o}] {time.perf_counter() - t_c:.1f}s", flush=True)
            items += item_rows(preds, target=tname, role="control", eval_dtype=d, option_order=o)
            # the FULL resolved config on control rows too: a control scored at a
            # non-default batch size or precision must be visible in the log.
            records.append(as_record(rep, arm=name, role="control",
                                     control_kind="zero_shot_logprob", trainable=0,
                                     seed=cfg["seed"], eval_dtype=d, option_order=o,
                                     smoke=cfg["eval_smoke"],
                                     **{"spec." + k: v for k, v in cfg.items()}))


    arch = ArchConfig(readout=cfg["readout"], readout_layer=cfg["readout_layer"],
                      max_options=cfg["max_options"], freeze_base=cfg["freeze_base"],
                      option_pool=cfg["option_pool"], residual=cfg["residual"],
                      logit_cap=cfg["logit_cap"], head_input_norm=cfg["head_input_norm"],
                      **dict(cfg["arch_extra"] or {}))
    hidden = text_hidden_size(lm)
    # Record what the readout index actually taps. Index k is the output of
    # layer k-1, and on this 3:1 hybrid an off-by-one lands on the other
    # attention type: the first sweep's "layer 15" was layer 14, linear.
    _tc = getattr(lm.config, "text_config", lm.config)
    _lt = list(getattr(_tc, "layer_types", []))
    if isinstance(cfg["readout_layer"], dict):
        # per-mode taps: record each mode's real layer, never a single number
        _t = {m: hidden_state_layer(int(i), _lt) for m, i in cfg["readout_layer"].items()}
        tapped = ({m: v[0] for m, v in _t.items()}, {m: v[1] for m, v in _t.items()})
    else:
        tapped = hidden_state_layer(cfg["readout_layer"], _lt)
    # Seed BEFORE the head is built. fit() seeds only after construction, so the
    # head's initial weights used to come from whatever RNG state the worker
    # process was in -- in practice the PREVIOUS arm's seed, or a fresh process's
    # default. Two "seed 17" arms matched only when both were preceded by a seed-17
    # arm; the same spec as a process's first arm did not. The head init now
    # depends on this arm's seed and nothing else.
    seed_everything(cfg["seed"])
    base_tower = getattr(lm, "model", lm)
    if cfg["freeze_base"]:
        tower = base_tower
    else:
        # A tower-training arm must never touch the worker's resident model: every
        # later arm on this worker, and every zero-shot control, reads it. So it
        # trains its own copy -- in fp32, because Adam steps of ~lr=2e-5 on bf16
        # weights of magnitude ~0.02 are below bf16's resolution and round to zero.
        tower = copy.deepcopy(base_tower).to(torch.float32)
        # The copy inherits requires_grad=False: the zero-shot control's
        # LogprobReadout froze every parameter of the resident model before this
        # arm was built. Without this line a "tuned" arm trains only its head.
        for p_ in tower.parameters():
            p_.requires_grad_(True)
        if cfg["grad_checkpointing"]:
            # use_reentrant=False: with the embedding frozen, the reentrant variant
            # sees inputs that do not require grad and returns NO gradients to the
            # layers -- the arm would train its head alone and report otherwise.
            tower.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
    model = DecisionModel(tower, hidden, arch,
                          # the base distribution is needed by residual arms AND by
                          # prior-anchored arms; a from-scratch arm with prior_kl
                          # would otherwise raise inside the first training step.
                          lm_head=lm.lm_head if (cfg["residual"] or cfg["prior_kl"]) else None
                          ).to(device)
    model.scorer.to(torch.float32)
    if not cfg["freeze_base"] and cfg["freeze_embeddings"]:
        # The embedding is tied to lm_head (254 M of 752 M). A readout head never
        # generates, so it is kept frozen by default; set freeze_embeddings=false
        # to tune it too.
        for p_ in tower.get_input_embeddings().parameters():
            p_.requires_grad_(False)
    if not cfg["freeze_base"]:
        n_tower = sum(p_.numel() for p_ in tower.parameters() if p_.requires_grad)
        if n_tower < cfg["min_trainable_tower"]:
            raise RuntimeError(f"freeze_base=False but only {n_tower:,} tower parameters are "
                               f"trainable (floor {cfg['min_trainable_tower']:,}); the arm would "
                               "silently train its head alone. An arm that trains fewer on "
                               "purpose sets min_trainable_tower explicitly.")
    from rsijev.evaluate import _bitwise_checksum
    resident_before = _bitwise_checksum(base_tower) if not cfg["freeze_base"] else None

    # A residual arm claims that at step 0 it IS the zero-shot control. Check that
    # on the real weights before training, not on a stub: a stub has no final norm
    # and cannot distinguish a base term taken after the norm from one taken before
    # it, or from the wrong layer.
    init_diff = None
    if cfg["residual"]:
        # canonical presentation: the check compares two readouts of the same
        # rows, and a shuffled training order would only add a permutation to both
        init_diff = residual_init_gap(model, lm, tok, holdout,
                                      EncodeConfig(layout=cfg["layout"], option_pool=cfg["option_pool"]),
                                      device=device, max_options=cfg["max_options"])
        print(f"    residual init vs zero-shot control: max |dp| = {init_diff:.2e} "
              f"({'OK' if init_diff <= RESIDUAL_TOL else 'INVALID'})", flush=True)

    probe = None
    if not cfg["freeze_base"]:
        probe = {n: p_.detach().clone() for n, p_ in list(tower.named_parameters())
                 if p_.requires_grad}
        # The FIRST trainable tensors: every readout tap depends on them. The last
        # ones do not -- a tap at readout 15 reads layer 14, so layers 15-23 and
        # the final norm get zero gradient by construction, and probing them
        # raised a false alarm on a tower that had in fact trained.
        probe = dict(list(probe.items())[:4])
    t0 = time.perf_counter()
    hist = fit(model, tok, train_cases, enc,
               FitConfig(objective=cfg["objective"], steps=cfg["steps"],
                         batch_size=cfg["batch_size"], lr_head=cfg["lr_head"],
                         lr_base=cfg["lr_base"], base_schedule=cfg["base_schedule"],
                         head_schedule=cfg["head_schedule"],
                         label_smoothing=cfg["label_smoothing"],
                         head_weight_decay=cfg["head_weight_decay"],
                         keep_last_k=cfg["keep_last_k"],
                         prior_kl=cfg["prior_kl"], rl=rl_cfg,
                         autocast_bf16=not cfg["freeze_base"],
                         **dict(cfg["fit_extra"] or {})),
               max_options=cfg["max_options"], seed=cfg["seed"], device=device)
    train_s = time.perf_counter() - t0
    R_sh, W_sh = _eval_shard_world(cfg)
    if R_sh:                                         # sharded eval: ranks > 0 predict their shard only; rank 0 prints, saves, scores
        sys.stdout.flush()
        sys.stdout = open(os.devnull, "w")
    if probe is not None:
        moved = {n: float((dict(tower.named_parameters())[n].detach() - v).abs().max())
                 for n, v in probe.items()}
        if not all(math.isfinite(v) for v in moved.values()):
            raise RuntimeError(f"tower weights went non-finite during training ({moved})")
        if max(moved.values()) == 0.0:
            raise RuntimeError(f"freeze_base=False but the tower did not move during training "
                               f"({moved}); gradients never reached it")
        print(f"    tower moved: max |dw| over probe tensors = {max(moved.values()):.3e}", flush=True)
    if resident_before is not None and _bitwise_checksum(base_tower) != resident_before:
        raise RuntimeError("a tower-training arm modified the worker's resident model; "
                           "every later arm and control on this worker would be contaminated")
    print(f"    trained {len(train_cases)} cases in {train_s:.0f}s  "
          f"loss {[round(h['loss'], 4) for h in hist['history']]}", flush=True)
    for h in hist["history"]:
        print("    " + " ".join(f"{k}={v}" for k, v in h.items()), flush=True)

    if cfg["save_dir"] and R_sh == 0:
        save_release(model, lm, cfg, Path(cfg["save_dir"]), tapped=tapped,
                     train_seconds=round(train_s), history=hist["history"],
                     n_train_cases=len(train_cases))

    for d, o, (tname, cases) in [(d, o, t) for d in eval_dtypes for o in eval_orders
                                 for t in targets.items() if _scored(t[0], o)]:
        t_e, ev = time.perf_counter(), {}
        preds = (predict if W_sh == 1 else _shard_predict(R_sh, W_sh))(
                        model, tok, cases, encs[o], max_options=cfg["max_options"],
                        device=device, batch_size=cfg["eval_batch_size"],
                        eval_dtype=DTYPES[d], fast=cfg["eval_fast"],
                        prefix_cache=cfg["eval_prefix_cache"],
                        token_budget=cfg["eval_token_budget"], max_rows=cfg["eval_max_rows"],
                        compile=cfg["eval_compile"], stats=ev)
        if R_sh:
            continue
        eval_s = time.perf_counter() - t_e
        items += item_rows(preds, target=tname, role="candidate", eval_dtype=d, option_order=o)
        rep = score_predictions(preds, target=tname, split="test")
        rec = as_record(rep, arm=name, role="candidate", eval_dtype=d, option_order=o,
                        trainable=model.trainable_parameters(),
                        train_seconds=round(train_s), n_train_cases=len(train_cases),
                        final_loss=hist["history"][-1]["loss"], history=hist["history"],
                        seed=cfg["seed"],
                        residual_init_max_abs_prob_diff=init_diff,
                        tapped_layer=tapped[0], tapped_layer_type=tapped[1],
                        linear_attn_kernel=LINEAR_ATTN_KERNEL,
                        valid=(init_diff is None or init_diff <= RESIDUAL_TOL),
                        eval_path=ev.get("eval_path"), eval_seconds=round(eval_s, 1),
                        smoke=cfg["eval_smoke"],
                        **{"spec." + k: v for k, v in cfg.items()})
        records.append(rec)
        ctrl = next((r for r in records if r["role"] == "control" and r["target"] == tname
                     and r["eval_dtype"] == d and r["option_order"] == o), None)
        if ctrl is None:
            print(f"    [{d}/{o}] {tname:16s} " + "  ".join(
                f"{m} acc {rec[f'{m}.accuracy']:.4f}" for m in ("choice", "noul", "score")
                if f"{m}.accuracy" in rec), flush=True)
            continue
        print(f"    [{d}/{o}] {tname:16s} minDS {rec['min_decision_score']:+7.2f} "
              f"(ctrl {ctrl['min_decision_score']:+7.2f})  "
              f"AURC {rec['pooled_aurc']:.4f} (ctrl {ctrl['pooled_aurc']:.4f})", flush=True)
        for m in ("choice", "noul", "score"):
            if f"{m}.accuracy" in rec:
                print(f"       {m:7s} acc {rec[f'{m}.accuracy']:.4f} "
                      f"(ctrl {ctrl[f'{m}.accuracy']:.4f})  DS {rec[f'{m}.decision_score']:+7.2f} "
                      f"(ctrl {ctrl[f'{m}.decision_score']:+7.2f})", flush=True)
    if R_sh:                                         # sharded eval: where fit.py used to exit ranks > 0, now after the eval
        import torch.distributed as _dist
        sys.stderr.flush()
        _dist.destroy_process_group()
        os._exit(0)
    if items_path is not None:
        import json as _json
        with open(items_path, "w") as fh:
            for row in items:
                fh.write(_json.dumps(row) + "\n")
    return records
