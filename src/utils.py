"""Shared utilities: config loading, the cache run_id, seeding, and run manifests.

Conventions enforced here (handoff §3):

* **run_id = ``<code_revision>_<config_hash>``** — embedded in every cache filename so that a
  change to *either* the code/data *or* the config produces a new key and stale activations can
  never silently feed changed code (the cache-poisoning guard). ``config_hash`` is keyed on the
  *resolved* config; ``code_revision`` is the git short SHA when the tracked source tree is clean,
  otherwise a content hash of the source tree (``wt<hash>``) so uncommitted edits still flip the
  key. We never key the cache on config alone.
* **Determinism** — :func:`set_all_seeds` fixes ``random``, ``numpy`` and ``torch`` seeds.
* **Reproducibility** — :func:`write_manifest` drops a JSON describing the run (timestamp, git SHA,
  config hash, model name+revision, dtype, device, library versions, resolved config).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

# --- source tree definition (what `code_revision` hashes / what counts as "code") -------------
# Globs are relative to the repo root. Keep this list aligned with anything that changes behavior,
# INCLUDING the dependency pins (a torch/transformers bump changes activations -> must flip run_id).
_SOURCE_GLOBS = ("src/**/*.py", "configs/*.yaml", "concepts/*.yaml", "templates/*.txt",
                 "requirements.txt", "pyproject.toml")
# Pathspecs for `git status` dirtiness (directory-level; git expands recursively).
_GIT_PATHS = ("src", "configs", "concepts", "templates", "requirements.txt", "pyproject.toml")
# Keys excluded from config hashing (ephemeral, non-semantic). Explicit denylist, NOT a prefix
# rule, so a future behavior-affecting field can never be silently dropped from the run_id.
_EPHEMERAL_CONFIG_KEYS = {"_config_path"}


# ---------------------------------------------------------------------------------------------
# Paths & logging
# ---------------------------------------------------------------------------------------------
def repo_root() -> Path:
    """Repo root = parent of the ``src/`` directory holding this file."""
    return Path(__file__).resolve().parent.parent


_LOG_CONFIGURED = False


def get_logger(name: str = "xling") -> logging.Logger:
    global _LOG_CONFIGURED
    if not _LOG_CONFIGURED:
        logging.basicConfig(
            level=os.environ.get("XLING_LOGLEVEL", "INFO"),
            format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        _LOG_CONFIGURED = True
    return logging.getLogger(name)


# ---------------------------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------------------------
def load_config(path: str | os.PathLike) -> dict:
    """Load a YAML config and stamp it with its source path (under ``_config_path``)."""
    p = Path(path)
    if not p.is_absolute():
        p = (repo_root() / p).resolve()
    with open(p, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config at {p} did not parse to a mapping.")
    cfg["_config_path"] = str(p)
    return cfg


def canonical_json(obj: Any) -> str:
    """Deterministic JSON: sorted keys, compact separators. Used for hashing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def _hashable_config(cfg: dict) -> dict:
    """Drop only the explicitly-ephemeral keys before hashing (see ``_EPHEMERAL_CONFIG_KEYS``)."""
    return {k: v for k, v in cfg.items() if k not in _EPHEMERAL_CONFIG_KEYS}


def config_hash(cfg: dict, n: int = 12) -> str:
    """Stable short hash of the *resolved* config (excluding underscore-prefixed keys)."""
    payload = canonical_json(_hashable_config(cfg)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:n]


# ---------------------------------------------------------------------------------------------
# Code revision  (git when clean, content-hash fallback otherwise)
# ---------------------------------------------------------------------------------------------
def _git(args: list[str], root: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=str(root), capture_output=True, text=True, timeout=10
        )
        if out.returncode != 0:
            return None
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def git_sha(root: Path | None = None, short: bool = True) -> str | None:
    root = root or repo_root()
    sha = _git(["rev-parse", "HEAD"], root)
    if sha is None:
        return None
    return sha[:8] if short else sha


def _iter_source_files(root: Path):
    for pattern in _SOURCE_GLOBS:
        yield from sorted(root.glob(pattern))


def source_hash(root: Path | None = None, n: int = 10) -> str:
    """Content hash over the tracked source tree (path + bytes), order-independent of FS."""
    root = root or repo_root()
    h = hashlib.sha256()
    for fp in _iter_source_files(root):
        try:
            rel = fp.relative_to(root).as_posix()
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            h.update(fp.read_bytes())
            h.update(b"\0")
        except OSError:
            continue
    return h.hexdigest()[:n]


def _source_tree_dirty(root: Path) -> bool:
    """True if the tracked source paths have uncommitted changes (or there's no git repo)."""
    status = _git(["status", "--porcelain", "--", *_GIT_PATHS], root)
    if status is None:  # not a git repo / git unavailable
        return True
    return bool(status.strip())


def code_revision(root: Path | None = None) -> str:
    """Code component of the run_id.

    * clean tracked source tree in a git repo with commits -> git short SHA (matches handoff).
    * otherwise (uncommitted edits, or no git) -> ``wt<source_hash>`` so any code/data edit
      flips the run_id and forces re-extraction.
    """
    root = root or repo_root()
    sha = git_sha(root, short=True)
    if sha is not None and not _source_tree_dirty(root):
        return sha
    return f"wt{source_hash(root)}"


def compute_run_id(cfg: dict, root: Path | None = None) -> str:
    """``run_id = <code_revision>_<config_hash>`` (filesystem-safe; only hex + ``wt``)."""
    return f"{code_revision(root)}_{config_hash(cfg)}"


# ---------------------------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------------------------
def set_all_seeds(seed: int) -> None:
    import random

    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:  # pragma: no cover - numpy always present in practice
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:  # pragma: no cover
        pass


# ---------------------------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------------------------
def _lib_versions() -> dict:
    import importlib.metadata as md
    import sys

    out = {"python": sys.version.split()[0]}
    for pkg in ("torch", "transformers", "transformer_lens", "nnsight", "numpy"):
        try:
            out[pkg] = md.version(pkg.replace("_", "-")) if pkg == "transformer_lens" else md.version(pkg)
        except Exception:
            out[pkg] = None
    return out


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_manifest(
    results_dir: str | os.PathLike,
    *,
    run_kind: str,
    cfg: dict,
    model_meta: dict | None = None,
    extra: dict | None = None,
    root: Path | None = None,
) -> Path:
    """Write a reproducibility manifest JSON to ``results_dir`` and return its path.

    ``run_kind`` is a short tag (e.g. ``"sanity"``, ``"extract"``, ``"tokenization"``).
    """
    root = root or repo_root()
    results_dir = Path(results_dir)
    if not results_dir.is_absolute():
        results_dir = root / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    rid = compute_run_id(cfg, root)
    manifest = {
        "run_kind": run_kind,
        "timestamp_utc": now_iso(),
        "run_id": rid,
        "git_sha": git_sha(root, short=False),
        "git_sha_short": git_sha(root, short=True),
        "source_hash": source_hash(root),
        "config_hash": config_hash(cfg),
        "config_path": cfg.get("_config_path"),
        "model": model_meta or {},
        "library_versions": _lib_versions(),
        "resolved_config": _hashable_config(cfg),
    }
    if extra:
        manifest["extra"] = extra

    out = results_dir / f"manifest_{run_kind}_{rid}.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False, default=str)
    return out


# ---------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------
def resolve_path(path: str | os.PathLike, root: Path | None = None) -> Path:
    root = root or repo_root()
    p = Path(path)
    return p if p.is_absolute() else (root / p)
