"""Aux QK-norm (v7.1-VL): the early-exit heads' option cross-attention with RMS-normalised
queries and keys and a bounded per-head temperature tau = 30 * sigmoid(qk_t).

  * switch off (every earlier release): no qk_t, the same parameters and the same logits as
    before, for aux and main heads alike
  * switch on: only aux heads get qk_t, created without RNG, so every other parameter equals
    the switch-off build; the main head is untouched
  * the QK path equals a hand-written reference, scores stay within tau, padded options are ignored
  * strict load: a qk_t head file loads only with the switch on, and a plain one only with it off
  * a cut release's main head (a promoted early-exit head with qk_t) loads the same way
  * serve.release: RSIJEV_AUX_QKNORM is a known serve_env switch; the v7.1-VL aliases are registered

CPU, no model download, under a second.

    python -m pytest tests/test_aux_qknorm.py -q
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsijev.arch import AUXQK_TAU_MAX, ArchConfig, OptionScorer  # noqa: E402

H, HEADS, K, B = 32, 4, 5, 3


def _cfg(**kw) -> ArchConfig:
    return ArchConfig(readout="option_xattn", xattn_heads=HEADS, xattn_combine="mlp",
                      xattn_mlp_hidden=16, max_options=8, **kw)


def _build(aux: bool, seed: int = 0) -> OptionScorer:
    torch.manual_seed(seed)
    return OptionScorer(H, _cfg(), aux=aux).eval()


def _inputs(seed: int = 1):
    g = torch.Generator().manual_seed(seed)
    dh = torch.randn(B, H, generator=g)
    oh = torch.randn(B, K, H, generator=g)
    mask = torch.ones(B, K, dtype=torch.bool)
    mask[1, 3:] = False
    mask[2, 2:] = False
    return dh, oh, mask


@pytest.fixture
def qk_on(monkeypatch):
    monkeypatch.setenv("RSIJEV_AUX_QKNORM", "1")


@pytest.fixture
def qk_off(monkeypatch):
    monkeypatch.delenv("RSIJEV_AUX_QKNORM", raising=False)


def test_switch_off_builds_and_scores_as_before(qk_off):
    a, m = _build(aux=True), _build(aux=False)
    assert not hasattr(a, "qk_t")
    sa, sm = a.state_dict(), m.state_dict()
    assert sa.keys() == sm.keys() and all(torch.equal(sa[k], sm[k]) for k in sa)
    dh, oh, mask = _inputs()
    with torch.no_grad():
        assert torch.equal(a(decision_h=dh, option_h=oh, option_mask=mask),
                           m(decision_h=dh, option_h=oh, option_mask=mask))


def test_switch_on_adds_qk_t_to_aux_heads_only(qk_on):
    a, m = _build(aux=True), _build(aux=False)
    assert not hasattr(m, "qk_t")
    assert a.qk_t.shape == (HEADS,)
    hd = H // HEADS
    tau = AUXQK_TAU_MAX * torch.sigmoid(a.qk_t.detach())
    assert torch.allclose(tau, torch.full((HEADS,), min(math.sqrt(hd), 0.95 * AUXQK_TAU_MAX)), atol=1e-5)
    # created last and without RNG: every other parameter equals the switch-off build
    sa, sm = a.state_dict(), m.state_dict()
    assert set(sa) - set(sm) == {"qk_t"}
    assert all(torch.equal(sa[k], sm[k]) for k in sm)


def test_main_head_is_unchanged_by_the_switch(monkeypatch):
    dh, oh, mask = _inputs()
    monkeypatch.delenv("RSIJEV_AUX_QKNORM", raising=False)
    off = _build(aux=False)
    monkeypatch.setenv("RSIJEV_AUX_QKNORM", "1")
    on = _build(aux=False)
    with torch.no_grad():
        assert torch.equal(off(decision_h=dh, option_h=oh, option_mask=mask),
                           on(decision_h=dh, option_h=oh, option_mask=mask))


def _reference(sc: OptionScorer, dh, oh, mask):
    """The aux QK-norm head written out step by step."""
    a = sc.attn
    D = a.embed_dim
    hd = D // HEADS
    q = sc.q(dh).unsqueeze(1)
    k, v = sc.k(oh), sc.v(oh)
    wq, wk, wv = a.in_proj_weight.chunk(3)
    bq, bk, bv = a.in_proj_bias.chunk(3)
    out = []
    for b in range(dh.shape[0]):
        heads = []
        for h in range(HEADS):
            sl = slice(h * hd, (h + 1) * hd)
            qh = F.linear(q[b], wq[sl], bq[sl])[0]                  # (hd,)
            kh = F.linear(k[b], wk[sl], bk[sl])                     # (K, hd)
            vh = F.linear(v[b], wv[sl], bv[sl])                     # (K, hd)
            qn = qh / torch.sqrt(qh.pow(2).mean() + 1e-6)
            kn = kh / torch.sqrt(kh.pow(2).mean(-1, keepdim=True) + 1e-6)
            tau = AUXQK_TAU_MAX * torch.sigmoid(sc.qk_t[h])
            s = tau * (kn @ qn) / hd
            assert float(s.abs().max()) <= float(tau) + 1e-4
            s = s.masked_fill(~mask[b], float("-inf"))
            heads.append(torch.softmax(s, -1) @ vh)
        ctx = a.out_proj(torch.cat(heads).unsqueeze(0))             # (1, D)
        c = ctx.expand_as(v[b])
        logit = sc.comb(torch.cat([v[b], v[b] * c, v[b] - c], dim=-1)).squeeze(-1)
        out.append(logit.masked_fill(~mask[b], float("-inf")))
    return torch.stack(out)


def test_qk_path_matches_the_reference(qk_on):
    sc = _build(aux=True)
    with torch.no_grad():
        sc.qk_t.copy_(torch.tensor([-2.0, 0.0, 1.0, 4.0]))          # different temperatures per head
    dh, oh, mask = _inputs()
    with torch.no_grad():
        got = sc(decision_h=dh, option_h=oh, option_mask=mask)
        ref = _reference(sc, dh, oh, mask)
    fin = torch.isfinite(ref)
    assert torch.equal(fin, torch.isfinite(got))
    assert torch.allclose(got[fin], ref[fin], atol=1e-5, rtol=1e-5)


def test_qk_path_differs_from_plain_attention_and_ignores_padding(qk_on):
    sc = _build(aux=True)
    dh, oh, mask = _inputs()
    with torch.no_grad():
        got = sc(decision_h=dh, option_h=oh, option_mask=mask)
        plain = OptionScorer(H, _cfg(), aux=False).eval()
        plain.load_state_dict({k: v for k, v in sc.state_dict().items() if k != "qk_t"})
        assert not torch.allclose(got[0], plain(decision_h=dh, option_h=oh, option_mask=mask)[0])
        oh2 = oh.clone()
        oh2[1, 3:] = 1e3 * torch.randn_like(oh2[1, 3:])              # padded options: must not matter
        assert torch.equal(got, sc(decision_h=dh, option_h=oh2, option_mask=mask))


def test_qk_t_gets_a_gradient(qk_on):
    sc = _build(aux=True).train()
    dh, oh, mask = _inputs()
    logits = sc(decision_h=dh, option_h=oh, option_mask=mask)
    logits[torch.isfinite(logits)].sum().backward()
    assert sc.qk_t.grad is not None and torch.isfinite(sc.qk_t.grad).all()


def _aux_heads(exits=(16, 20)) -> nn.ModuleDict:
    torch.manual_seed(0)
    return nn.ModuleDict({str(x): OptionScorer(H, _cfg(), aux=True) for x in exits})


def test_strict_load_needs_the_switch_that_trained_the_heads(monkeypatch):
    from serve.release import check_aux_qknorm
    monkeypatch.setenv("RSIJEV_AUX_QKNORM", "1")
    qk_sd = _aux_heads().state_dict()
    assert {k for k in qk_sd if k.endswith(".qk_t")} == {"16.qk_t", "20.qk_t"}
    check_aux_qknorm(qk_sd)
    _aux_heads().load_state_dict(qk_sd)                              # strict, switch on: loads
    monkeypatch.delenv("RSIJEV_AUX_QKNORM")
    plain_sd = _aux_heads().state_dict()
    check_aux_qknorm(plain_sd)
    _aux_heads().load_state_dict(plain_sd)                           # strict, switch off: loads
    with pytest.raises(RuntimeError, match="RSIJEV_AUX_QKNORM=1"):
        check_aux_qknorm(qk_sd)
    with pytest.raises(RuntimeError, match="qk_t"):
        _aux_heads().load_state_dict(qk_sd)                          # strict refuses unexpected qk_t
    monkeypatch.setenv("RSIJEV_AUX_QKNORM", "1")
    with pytest.raises(RuntimeError, match="no qk_t"):
        check_aux_qknorm(plain_sd)
    with pytest.raises(RuntimeError, match="qk_t"):
        _aux_heads().load_state_dict(plain_sd)                       # strict refuses missing qk_t


def test_serve_env_knows_the_switch(monkeypatch):
    from serve.release import SERVE_ENV_FLAGS, apply_serve_env
    assert "RSIJEV_AUX_QKNORM" in SERVE_ENV_FLAGS
    for k in SERVE_ENV_FLAGS:     # setenv first so monkeypatch restores what apply_serve_env writes
        monkeypatch.setenv(k, "x")
        monkeypatch.delenv(k)
    env = {"RSIJEV_OPTION_ECHO": "1", "RSIJEV_PREFIX_BIDIR": "1", "RSIJEV_AUX_QKNORM": "1"}
    assert apply_serve_env({"serve_env": env}) == env
    import os
    assert os.environ["RSIJEV_AUX_QKNORM"] == "1"
    monkeypatch.setenv("RSIJEV_AUX_QKNORM", "0")
    with pytest.raises(RuntimeError, match="RSIJEV_AUX_QKNORM=1"):
        apply_serve_env({"serve_env": env})


def test_the_release_alias_is_registered():
    from serve.release import LATEST, REPOS
    assert REPOS["v7.1-vl-4b"] == "shgao/rsi-jev-v7.1-vl-4b"
    assert LATEST == "v7.1-vl-4b"
    assert REPOS["v7.1-vl-3b"] == "shgao/rsi-jev-v7.1-vl-3b"
    assert REPOS["v7.0-vl-4b"] == "shgao/rsi-jev-v7.0-vl-4b"


def test_an_early_exit_head_promoted_to_main_loads_with_the_switch(monkeypatch):
    """A cut release (v7.1-VL 3B and smaller) ships an early-exit head as scorer.safetensors: a
    single head's state with a bare "qk_t" key, loaded into an aux-style OptionScorer."""
    from serve.release import check_aux_qknorm
    monkeypatch.setenv("RSIJEV_AUX_QKNORM", "1")
    head = _aux_heads()["20"]
    sd = head.state_dict()
    assert "qk_t" in sd
    check_aux_qknorm(sd)
    torch.manual_seed(1)
    main = OptionScorer(H, _cfg(), aux=True).eval()
    main.load_state_dict(sd)
    dh, oh, mask = _inputs()
    with torch.no_grad():
        assert torch.equal(main(decision_h=dh, option_h=oh, option_mask=mask),
                           head.eval()(decision_h=dh, option_h=oh, option_mask=mask))
    monkeypatch.delenv("RSIJEV_AUX_QKNORM")
    with pytest.raises(RuntimeError, match="RSIJEV_AUX_QKNORM=1"):
        check_aux_qknorm(sd)
