"""What a Mac user (MLX backend, no torch) gets now that LATEST is v7.1-VL 4B, whose QK-norm heads
the MLX backend does not run: every path without a model names the newest MLX build instead of
failing on a torch import or a key mismatch. CPU, no model download; the MLX backend is faked.

    python -m pytest tests/test_mlx_default.py -q
"""
from __future__ import annotations

import argparse
import builtins
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def test_mlx_latest_is_a_registered_mlx_build_and_decide_stays_on_it(monkeypatch):
    from serve import autostart
    from serve.release import LATEST, MLX_LATEST, REPOS
    assert LATEST == "v7.1-vl-4b"
    assert MLX_LATEST == "v7.0-vl-3b-mlx-4bit" and MLX_LATEST in REPOS
    monkeypatch.delenv("RSIJEV_DECIDE_MODEL", raising=False)
    monkeypatch.setenv("RSIJEV_BACKEND", "mlx")                 # fake: a Mac with MLX
    assert autostart.backend() == "mlx"
    assert autostart.model_ref() == REPOS[MLX_LATEST]          # decide's model is unchanged
    monkeypatch.setenv("RSIJEV_BACKEND", "torch")
    assert autostart.model_ref() == "shgao/rsi-jev-v7.0-vl-3b"


def test_serve_without_a_model_on_mlx_names_the_mlx_build():
    from serve.server import serve
    a = argparse.Namespace(ckpt=None, model=None, backend="mlx", profile=None)
    with pytest.raises(SystemExit, match="v7.0-vl-3b-mlx-4bit"):
        serve(a)


def test_serve_without_a_model_on_torch_names_the_latest():
    from serve.server import serve
    a = argparse.Namespace(ckpt=None, model=None, backend="torch", profile=None)
    with pytest.raises(SystemExit, match="v7.1-vl-4b"):
        serve(a)


def test_bench_without_torch_says_what_to_run(monkeypatch):
    from serve import bench
    real = builtins.__import__

    def no_torch(name, *args, **kw):                            # fake: torch not installed
        if name == "torch" or name.startswith("torch."):
            raise ImportError("No module named 'torch'")
        return real(name, *args, **kw)
    monkeypatch.setattr(builtins, "__import__", no_torch)
    a = argparse.Namespace(ckpt=None, model=None, model_opt=None, profile=None, device=None,
                           dtype=None, repeat=1)
    with pytest.raises(SystemExit, match="rsi-jev serve v7.0-vl-3b-mlx-4bit"):
        bench.run(a)


def test_mlx_loader_refuses_a_non_mlx_package_naming_the_mlx_build(tmp_path):
    pytest.importorskip("mlx.core")
    from rsijev.mlx.serving import load_for_serving
    (tmp_path / "meta.json").write_text("{}")                    # a release package, no mlx.json
    with pytest.raises(SystemExit, match="v7.0-vl-3b-mlx-4bit"):
        load_for_serving(str(tmp_path))
