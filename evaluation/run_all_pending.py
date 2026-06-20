"""Run all PENDING sweep + ablation experiments unattended, one method at a time.

Designed to be launched ONCE as a background job and left to run to completion
(e.g. overnight) with no further interaction:

    caffeinate -i uv run python -m evaluation.run_all_pending        # keep Mac awake
    # or, to preview without running anything:
    uv run python -m evaluation.run_all_pending --dry-run

Robustness:
  * Runs each (config, method) pair individually -> one failure NEVER stops the
    batch (continue-on-error; the traceback is logged and we move on).
  * Each run writes its imputed CSV + metrics JSON to disk immediately, so a crash
    loses at most the in-flight run.
  * RESUME: a (config, method) whose metrics_<method>.json already exists AND is a
    complete result (has a "model" block, i.e. not a timeout/partial) is SKIPPED,
    so re-launching after an interruption never redoes finished work.
  * run_experiment.run() enforces a per-method timeout (default 1800s) -> a stuck
    method is killed and recorded as "timeout", it cannot hang the batch.

Progress + per-run timing/status go to stdout AND evaluation/output/run_all_pending.log.
Single seed (configs use their default seed; this driver sets nothing extra).
"""

from __future__ import annotations

import json
import sys
import time
import tomllib
import traceback
from datetime import datetime
from pathlib import Path

from evaluation.run_experiment import run

# Pending configs, ordered cheap/twilight-only first (fail fast), brits-heavy
# sweeps last. Keep this list explicit so the batch is exactly what we intend.
CONFIGS = [
    # --- Ablation: Relation (kan_b_trad 1y, twilight only) ---
    "evaluation/experiment.kan_b_trad_rel_e0.toml",
    "evaluation/experiment.kan_b_trad_rel_e2.toml",
    "evaluation/experiment.kan_b_trad_rel_e4.toml",
    "evaluation/experiment.kan_b_trad_rel_e6.toml",
    # --- Ablation: Twin availability (kan_b_trad, twilight only) ---
    "evaluation/experiment.kan_b_trad_twin1.toml",
    "evaluation/experiment.kan_b_trad_twin3.toml",
    # --- Ablation: DGAB off (5 datasets, twilight only) ---
    "evaluation/experiment.lyn_l_tprh_dgaboff.toml",
    "evaluation/experiment.kan_b_trad_dgaboff.toml",
    "evaluation/experiment.kpc_u_radflux_dgaboff.toml",
    "evaluation/experiment.s5_seb9_dgaboff.toml",
    "evaluation/experiment.s21_seb10alb_dgaboff.toml",
    # --- Data-size sweep (LYN_L, 4 methods incl. brits) ---
    "evaluation/experiment.lyn_l_tprh_0p5y.toml",
    "evaluation/experiment.lyn_l_tprh_1y.toml",
    "evaluation/experiment.lyn_l_tprh_2y.toml",
    "evaluation/experiment.lyn_l_tprh_3y.toml",
    # --- Missing-ratio sweep (LYN_L 2y, 4 methods incl. brits) ---
    "evaluation/experiment.lyn_l_tprh_mr10.toml",
    "evaluation/experiment.lyn_l_tprh_mr30.toml",
    "evaluation/experiment.lyn_l_tprh_mr50.toml",
    "evaluation/experiment.lyn_l_tprh_mr70.toml",
]

LOG = Path("evaluation/output/run_all_pending.log")


def log(msg: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def is_complete(output_dir: str, method: str) -> bool:
    """True if a complete (non-timeout) result already exists for this run."""
    p = Path(output_dir) / f"metrics_{method}.json"
    if not p.exists():
        return False
    try:
        return "model" in json.loads(p.read_text())
    except Exception:
        return False


def build_plan() -> list[tuple[str, str, dict]]:
    plan: list[tuple[str, str, dict]] = []
    for c in CONFIGS:
        if not Path(c).exists():
            log(f"WARN  config not found, skipping: {c}")
            continue
        cfg = tomllib.load(open(c, "rb"))
        for m in cfg["methods"]:
            plan.append((c, m, cfg))
    return plan


def main(argv: list[str]) -> int:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    dry = "--dry-run" in argv
    plan = build_plan()
    total = len(plan)

    if dry:
        print(f"DRY RUN — {len(CONFIGS)} configs, {total} method-runs:")
        for i, (c, m, cfg) in enumerate(plan, 1):
            out = cfg["data"]["output_dir"]
            state = "done(skip)" if is_complete(out, m) else "PENDING"
            print(f"  {i:2d}/{total}  {Path(c).name:38s} :: {m:20s} -> {out}  [{state}]")
        return 0

    results: list[tuple[str, str, str, float]] = []
    t_all = time.perf_counter()
    log(f"==== START batch: {len(CONFIGS)} configs, {total} method-runs ====")
    for i, (c, m, cfg) in enumerate(plan, 1):
        out = cfg["data"]["output_dir"]
        tag = f"{Path(c).name} :: {m}"
        if is_complete(out, m):
            log(f"[{i}/{total}] SKIP (already complete) {tag}")
            results.append((c, m, "skip", 0.0))
            continue
        log(f"[{i}/{total}] RUN  {tag} -> {out}")
        t0 = time.perf_counter()
        try:
            rep = run({**cfg, "method": m})
            dt = time.perf_counter() - t0
            status = rep.get("status", "ok")
            results.append((c, m, status, dt))
            log(f"[{i}/{total}] DONE {tag}  status={status}  {dt / 60:.1f} min")
        except Exception as e:  # never let one run kill the batch
            dt = time.perf_counter() - t0
            results.append((c, m, "ERROR", dt))
            log(f"[{i}/{total}] ERROR {tag}  {dt / 60:.1f} min  {type(e).__name__}: {e}")
            log(traceback.format_exc())

    tot = time.perf_counter() - t_all
    log(f"\n==== BATCH COMPLETE in {tot / 60:.1f} min ({tot / 3600:.1f} h) ====")
    by_status: dict[str, int] = {}
    for *_, s, _dt in [(c, m, s, dt) for (c, m, s, dt) in results]:
        by_status[s] = by_status.get(s, 0) + 1
    log("status counts: " + ", ".join(f"{k}={v}" for k, v in sorted(by_status.items())))
    log("per-run:")
    for c, m, s, dt in results:
        log(f"  {s:7s} {dt / 60:6.1f}m  {Path(c).name} :: {m}")
    fails = [(c, m) for c, m, s, _ in results if s in ("ERROR", "timeout")]
    if fails:
        log(f"ATTENTION: {len(fails)} run(s) failed/timed out:")
        for c, m in fails:
            log(f"  {Path(c).name} :: {m}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
