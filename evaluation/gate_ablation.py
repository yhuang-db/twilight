"""Backward-calibration gate ablation (method_v14 §8.4/§9), current masking policy.

Trains the canonical twilight model twice on identical data/splits/seed -- once
with the reliability gate ON (learnable) and once OFF -- then scores both against
ground truth under the label-driven categories. For the ON arm it also reports
the realized per-block gate openness (mean of the sigmoid gate over the actual
inference cells) plus the learned (w_g, b_g) scalars.

Usage:
    uv run python -m evaluation.gate_ablation evaluation/experiment.lyn_l_tprh.toml \
        [--out evaluation/output/gate_ablation_v14] [--epochs N] [--seed S] \
        [--arms on,off]
"""

from __future__ import annotations

import argparse
import json
import tomllib
from pathlib import Path

import pandas as pd
import torch

from method.twilight import DEFAULTS, _pick_device
from method.twilight.data import prepare
from method.twilight.infer import impute_full
from method.twilight.train import train

from . import metrics


def _load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["time"])


def run_arm(cfg: dict, hp: dict, device: torch.device, capture_gate: bool):
    """Train one arm and return (imputed DataFrame, model, bundle)."""
    data, problem = cfg["data"], cfg["problem"]
    aws_variables = problem["aws_variables"]
    bundle = prepare(
        _load_csv(data["gappy"]),
        _load_csv(data["era5"]),
        aws_variables,
        problem["era5_variables"],
        problem["twin"],
        relationships=hp.get("relationships"),
        val_frac=float(hp["val_frac"]),
        val_shares=hp.get("val_shares"),
        val_lengths=hp.get("val_lengths"),
        mask_seed=int(hp.get("mask_seed", 0)),
    )
    model = train(bundle, hp, device)
    if capture_gate:
        for blk in model.blocks:
            if hasattr(blk, "w_g"):
                blk.capture_gate = True
                blk._g_sum, blk._g_cnt = 0.0, 0
                blk._c_hist = torch.zeros(10)
                blk._c_min = 1.0
    imputed = impute_full(model, bundle, hp, device)
    out = pd.DataFrame(imputed, columns=aws_variables)
    out.insert(0, "time", bundle.index.to_numpy())
    return out, model, bundle


def gate_openness(model) -> list[dict]:
    """Per-block realized gate openness + learned scalars (ON arm only)."""
    rows = []
    for i, blk in enumerate(model.blocks):
        if not hasattr(blk, "w_g"):
            continue
        w, b = blk.w_g.detach().item(), blk.b_g.detach().item()
        mean_g = blk._g_sum / blk._g_cnt if blk._g_cnt else None
        ch = blk._c_hist
        tot = float(ch.sum())
        rows.append(
            {
                "block": i,
                "mean_open": mean_g,  # realized mean gate over inference cells
                "w_g": w,
                "b_g": b,
                "open_at_c1": float(
                    torch.sigmoid(torch.tensor(w + b))
                ),  # full-quality ctx
                "open_at_c0": float(torch.sigmoid(torch.tensor(b))),  # no observed ctx
                "c_min": blk._c_min,  # lowest context-quality seen
                "c_lowtail_frac": float(ch[:3].sum() / tot)
                if tot
                else None,  # frac of cells with c < 0.3
                "c_hist": [float(x) for x in ch],  # 10 bins over [0, 1]
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out", default="evaluation/output/gate_ablation_v14")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--arms", default="on,off")
    args = ap.parse_args()

    with open(args.config, "rb") as f:
        cfg = tomllib.load(f)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    data, problem = cfg["data"], cfg["problem"]
    aws_variables = problem["aws_variables"]
    truth = _load_csv(data["truth"])
    gappy = _load_csv(data["gappy"])
    segments = pd.read_csv(data["segments"], parse_dates=["start_time", "end_time"])

    base_hp = {**DEFAULTS, **cfg.get("twilight", {})}
    if args.epochs is not None:
        base_hp["epochs"] = args.epochs
    device = _pick_device(str(base_hp["device"]))
    seeds = [int(s) for s in args.seeds.split(",")]
    arms = [a.strip() for a in args.arms.split(",")]
    print(f"[gate_ablation] device={device} epochs={base_hp['epochs']} seeds={seeds}")

    # reports[arm] = list over seeds of the metrics report; gate_rows[seed] = openness
    reports: dict[str, list[dict]] = {a: [] for a in arms}
    gate_rows: dict[int, list[dict]] = {}
    for seed in seeds:
        for arm in arms:
            print(f"\n===== seed {seed} | ARM gate={arm} =====")
            hp = {**base_hp, "gate": arm, "seed": seed}
            imputed, model, _ = run_arm(cfg, hp, device, capture_gate=(arm == "on"))
            imputed.to_csv(out_dir / f"imputed_gate_{arm}_s{seed}.csv", index=False)
            report = {
                "arm": arm,
                "seed": seed,
                "model": metrics.evaluate(
                    imputed, truth, gappy, aws_variables, segments
                ),
            }
            if arm == "on":
                report["gate_openness"] = gate_openness(model)
                gate_rows[seed] = report["gate_openness"]
            (out_dir / f"metrics_gate_{arm}_s{seed}.json").write_text(
                json.dumps(report, indent=2)
            )
            reports[arm].append(report)

    _write_comparison(reports, gate_rows, aws_variables, out_dir, base_hp, seeds)


def _agg(values: list[float]) -> tuple[float, float]:
    """mean, sample std (0 when a single value)."""
    n = len(values)
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / (n - 1) if n > 1 else 0.0
    return mean, var**0.5


def _rmse_list(seed_reports: list[dict], v: str, cat: str) -> list[float]:
    out = []
    for r in seed_reports:
        m = r["model"][v]
        e = m if cat == "overall" else m["by_category"][cat]
        if e is not None:
            out.append(e["rmse"])
    return out


def _write_comparison(reports, gate_rows, aws_variables, out_dir, hp, seeds) -> None:
    cats = ["overall"] + metrics.GAP_CATEGORIES
    lines: list[str] = []

    def emit(s=""):
        print(s)
        lines.append(s)

    emit(
        f"Gate ablation | twilight (L={hp['num_layers']}, "
        f"{hp['epochs']}ep, seeds {seeds}) | current masking policy"
    )
    emit(
        "RMSE physical units, mean+/-std over seeds; delta = on - off (neg = gate helps)\n"
    )

    on_r, off_r = reports.get("on"), reports.get("off")
    agg: dict = {}
    if on_r and off_r:
        for v in aws_variables:
            rng = on_r[0]["model"][v]["range"]
            emit(f"{v}  (range={rng:.2f})")
            emit(f"  {'category':22s} {'off':>14s} {'on':>14s} {'delta':>9s} {'%':>8s}")
            agg[v] = {}
            for c in cats:
                off_v = _rmse_list(off_r, v, c)
                on_v = _rmse_list(on_r, v, c)
                if not off_v or not on_v:
                    continue
                om, osd = _agg(off_v)
                nm, nsd = _agg(on_v)
                # paired delta per seed (same seed on/off share data + splits)
                deltas = [a - b for a, b in zip(on_v, off_v)]
                dm, dsd = _agg(deltas)
                pct = 100.0 * dm / om if om else 0.0
                tag = "better" if dm < 0 else "worse"
                emit(
                    f"  {c:22s} {om:7.3f}+/-{osd:.3f} {nm:7.3f}+/-{nsd:.3f} "
                    f"{dm:+9.3f} {pct:+7.1f}% {tag}"
                )
                agg[v][c] = {
                    "off_mean": om,
                    "off_std": osd,
                    "on_mean": nm,
                    "on_std": nsd,
                    "delta_mean": dm,
                    "delta_std": dsd,
                    "pct": pct,
                }
            emit()

    if gate_rows:
        emit(
            "Per-block gate openness (ON arm; mean over inference cells, avg over seeds)"
        )
        emit(
            f"  {'block':>5s} {'mean_open':>16s} {'w_g':>14s} {'b_g':>14s} "
            f"{'c_min':>7s} {'c<0.3':>7s}"
        )
        n_blocks = len(next(iter(gate_rows.values())))
        gate_agg = []
        hist_total = [0.0] * 10
        for i in range(n_blocks):
            opens = [gate_rows[s][i]["mean_open"] for s in gate_rows]
            wgs = [gate_rows[s][i]["w_g"] for s in gate_rows]
            bgs = [gate_rows[s][i]["b_g"] for s in gate_rows]
            cmins = [gate_rows[s][i]["c_min"] for s in gate_rows]
            ltf = [gate_rows[s][i]["c_lowtail_frac"] for s in gate_rows]
            om, osd = _agg(opens)
            wm, wsd = _agg(wgs)
            bm, bsd = _agg(bgs)
            cminm, _ = _agg(cmins)
            ltfm, _ = _agg(ltf)
            for s in gate_rows:
                for k in range(10):
                    hist_total[k] += gate_rows[s][i]["c_hist"][k]
            emit(
                f"  {i:5d} {om:8.3f}+/-{osd:.3f} {wm:7.3f}+/-{wsd:.3f} "
                f"{bm:7.3f}+/-{bsd:.3f} {cminm:7.3f} {ltfm:7.3f}"
            )
            gate_agg.append(
                {
                    "block": i,
                    "mean_open": om,
                    "mean_open_std": osd,
                    "w_g": wm,
                    "b_g": bm,
                    "open_at_c1": _agg(
                        [gate_rows[s][i]["open_at_c1"] for s in gate_rows]
                    )[0],
                    "open_at_c0": _agg(
                        [gate_rows[s][i]["open_at_c0"] for s in gate_rows]
                    )[0],
                    "c_min": cminm,
                    "c_lowtail_frac": ltfm,
                }
            )
        agg["gate_openness"] = gate_agg

        # Pre-screen: gate-input c distribution over [0,1] (all blocks+seeds).
        # A fat low tail => genuinely low-quality context exists for the gate to
        # act on; pinned near 1 => no dynamic range, gate cannot help.
        gtot = sum(hist_total) or 1.0
        emit("\nGate-input c distribution (pre-screen; bins of 0.1 over [0,1])")
        emit("  " + " ".join(f"{lo / 10:.1f}" for lo in range(10)))
        emit("  " + " ".join(f"{100 * h / gtot:4.1f}" for h in hist_total) + "   (%)")
        low = 100 * sum(hist_total[:3]) / gtot  # c < 0.3
        verdict = (
            "LOW TAIL PRESENT -> gate has room to act"
            if low >= 1.0
            else "c pinned high -> gate has little/no room (expect ~neutral)"
        )
        emit(f"  fraction c<0.3 = {low:.2f}%  =>  {verdict}")
        agg["c_hist_total_pct"] = [100 * h / gtot for h in hist_total]

    (out_dir / "COMPARISON.txt").write_text("\n".join(lines))
    (out_dir / "aggregate.json").write_text(json.dumps(agg, indent=2))
    print(f"\nwrote: {out_dir / 'COMPARISON.txt'}")
    print(f"       {out_dir / 'aggregate.json'}")


if __name__ == "__main__":
    main()
