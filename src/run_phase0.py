"""Phase 0 orchestrator: tokenization -> extraction -> sanity gate, loading the model ONCE.

This is the single entry point that runs the whole Phase 0 pipeline end-to-end and reuses one
:class:`~src.models.ModelHandle` across all three stages (loading a 1.7B model is the expensive
part). With ``configs/phase0_mock.yaml`` it is the offline integration test; with
``configs/phase0_dev.yaml`` (GPU) it produces the real go/no-go verdict.

    python -m src.run_phase0 --config configs/phase0_dev.yaml
"""

from __future__ import annotations

import argparse

from . import extract, sanity
from . import tokenization as tk
from . import models
from .utils import get_logger, load_config, set_all_seeds, write_manifest

log = get_logger("run_phase0")


def run(cfg: dict) -> dict:
    set_all_seeds(cfg.get("seed", 0))
    handle = models.load_model(cfg["model"], seed=cfg.get("seed", 0))
    log.info("Loaded model: %s", handle.meta())

    log.info("== Stage 1/3: tokenization verification + report ==")
    tok = tk.run_tokenization(cfg, model_handle=handle)

    log.info("== Stage 2/3: activation extraction + cache ==")
    ext = extract.run_extraction(cfg, model_handle=handle)

    log.info("== Stage 3/3: bilingual-competence sanity gate ==")
    san = sanity.run_sanity(cfg, model_handle=handle)

    write_manifest(cfg["paths"]["results_dir"], run_kind="phase0", cfg=cfg,
                   model_meta=handle.meta(),
                   extra={"stages": ["tokenization", "extract", "sanity"],
                          "verdict": san["verdict"]["verdict"]})
    log.info("PHASE 0 COMPLETE — verdict: %s", san["verdict"]["verdict"])
    return {"tokenization": tok, "extraction": ext, "sanity": san}


def main():
    ap = argparse.ArgumentParser(description="Run the full Phase 0 pipeline.")
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    out = run(load_config(args.config))
    vd = out["sanity"]["verdict"]
    print(f"\n=== PHASE 0 VERDICT: {vd['verdict']} ===\n{vd['recommendation']}")


if __name__ == "__main__":
    main()
