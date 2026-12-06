#!/usr/bin/env python3
"""Pre-extract 5-seed UCSF-PDGM clinical subgroup stratification & metadata control for Table 7.

Zero-GPU local script reading only archived 35/35 sealed-test metrics.json files.
Outputs structured JSON and Markdown summary under experiments/.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
from scipy.stats import wilcoxon

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS = ROOT / "experiments" / "runs"
SEEDS = [42, 123, 2026, 777, 999]
CONDS = ["clean", "drop_t1c", "drop_flair", "drop_clinical", "noise_t1c", "misalign_flair", "noise_flair"]

MODELS = [
    ("Official MedSegX", "official_medsegx_ucsf_full495_seed{s}"),
    ("Official Huang2025", "official_huang2025_ucsf_full495_seed{s}"),
    ("fixed_early", "ucsf_full495_fixed_early_seed{s}"),
    ("fixed_gated", "ucsf_full495_fixed_gated_seed{s}"),
    ("static_evidential", "ucsf_full495_static_evidential_seed{s}"),
    ("smmf_style", "ucsf_full495_smmf_style_seed{s}"),
    ("FUSEvolve-Med", "ucsf_full495_v243_fusevolve_med_seed{s}"),
]

SUBGROUPS: List[Tuple[str, str, Callable[[Dict[str, Any]], bool]]] = [
    ("WHO_Grade_4", "WHO Grade IV", lambda m: int(m.get("who_grade", 0)) == 4),
    ("WHO_Grade_3", "WHO Grade III", lambda m: int(m.get("who_grade", 0)) == 3),
    ("WHO_Grade_2", "WHO Grade II", lambda m: int(m.get("who_grade", 0)) == 2),
    ("IDH_wildtype", "IDH-wildtype", lambda m: str(m.get("idh", "")).lower() == "wildtype"),
    ("IDH_mutant", "IDH-mutant", lambda m: str(m.get("idh", "")).lower() != "wildtype"),
    ("BraTS21_overlap", "BraTS21 Overlap", lambda m: bool(m.get("brats21_id"))),
    ("Non_BraTS21", "Non-BraTS21 (0-Overlap)", lambda m: not bool(m.get("brats21_id"))),
]


def get_tm(d: Dict[str, Any]) -> Dict[str, Any]:
    for k in ("test", "test_metrics", "sealed_test", "results"):
        if k in d and isinstance(d[k], dict) and "clean" in d[k]:
            return d[k]
    return d


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 2026) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    diff = a - b
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def main() -> None:
    splits = json.loads((ROOT / "data/ucsf_pdgm_full/splits/splits_5seed.json").read_text(encoding="utf-8"))
    case_meta = {c["case_id"]: c for c in splits["cases"]}

    # Load per-seed patient-level arrays for every model & condition
    per_seed_pts: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for name, tmpl in MODELS:
        per_seed_pts[name] = {}
        for s in SEEDS:
            fp = RUNS / tmpl.format(s=s) / "metrics.json"
            if not fp.exists():
                raise FileNotFoundError(f"Missing sealed-test run: {fp}")
            d = json.loads(fp.read_text(encoding="utf-8"))
            tm = get_tm(d)
            cids = list(tm["clean"].get("case_ids", splits["random_seeds"][str(s)]["test"]))
            cond_arrs: Dict[str, np.ndarray] = {}
            for c in CONDS:
                e = tm.get(c, tm["clean"] if c == "drop_clinical" else None)
                if e is None or "patient_dices" not in e:
                    raise ValueError(f"Missing patient_dices for {name} seed={s} cond={c}")
                cond_arrs[c] = np.asarray(e["patient_dices"], dtype=np.float64)
            mean7_arr = np.mean([cond_arrs[c] for c in CONDS], axis=0)
            per_seed_pts[name][s] = {
                "case_ids": cids,
                "conds": cond_arrs,
                "mean7": mean7_arr,
                "clean_hd95": float(tm["clean"].get("hd95_mean", tm["clean"].get("mean_hd95", np.nan))),
                "drop_clin_hd95": float(tm.get("drop_clinical", tm["clean"]).get("hd95_mean", tm.get("drop_clinical", tm["clean"]).get("mean_hd95", np.nan))),
            }

    # Verify identical case_id order across all models per seed
    for s in SEEDS:
        ref_cids = per_seed_pts["FUSEvolve-Med"][s]["case_ids"]
        for name, _ in MODELS:
            if per_seed_pts[name][s]["case_ids"] != ref_cids:
                raise ValueError(f"Case ID order mismatch on seed={s} for {name}")

    # Subgroup indices per seed & pooled
    sub_seed_idx: Dict[str, Dict[int, List[int]]] = {}
    sub_pooled_counts: Dict[str, int] = {}
    sub_seed_counts: Dict[str, List[int]] = {}
    for skey, _, fn in SUBGROUPS:
        sub_seed_idx[skey] = {}
        counts = []
        for s in SEEDS:
            cids = per_seed_pts["FUSEvolve-Med"][s]["case_ids"]
            idx = [i for i, cid in enumerate(cids) if fn(case_meta[cid])]
            sub_seed_idx[skey][s] = idx
            counts.append(len(idx))
        sub_seed_counts[skey] = counts
        sub_pooled_counts[skey] = int(sum(counts))

    # Build subgroup tables for 7-Cond Mean and Clean Dice
    subgroup_results: Dict[str, Dict[str, Any]] = {"mean7": {}, "clean": {}, "non_brats21_by_cond": {}}
    for metric_key in ("mean7", "clean"):
        for skey, sdisp, _ in SUBGROUPS:
            entry: Dict[str, Any] = {
                "display": sdisp,
                "pooled_n": sub_pooled_counts[skey],
                "per_seed_n": sub_seed_counts[skey],
                "models": {},
                "paired_vs_fixed_gated": {},
            }
            pooled_arrays: Dict[str, np.ndarray] = {}
            for name, _ in MODELS:
                seed_means = []
                pooled_vals = []
                for s in SEEDS:
                    idx = sub_seed_idx[skey][s]
                    arr = per_seed_pts[name][s]["mean7"] if metric_key == "mean7" else per_seed_pts[name][s]["conds"]["clean"]
                    if idx:
                        vals = arr[idx]
                        seed_means.append(float(vals.mean()))
                        pooled_vals.append(vals)
                p_arr = np.concatenate(pooled_vals) if pooled_vals else np.array([], dtype=np.float64)
                pooled_arrays[name] = p_arr
                entry["models"][name] = {
                    "seed_mean": round(float(np.mean(seed_means)), 4),
                    "seed_std": round(float(np.std(seed_means, ddof=1)), 4),
                    "pooled_mean": round(float(p_arr.mean()), 4),
                    "pooled_std": round(float(p_arr.std(ddof=1)), 4),
                    "per_seed": [round(x, 4) for x in seed_means],
                }
            # Paired test: FUSEvolve-Med vs strongest unified baseline (fixed_gated)
            a = pooled_arrays["FUSEvolve-Med"]
            b = pooled_arrays["fixed_gated"]
            delta, lo, hi = paired_bootstrap_ci(a, b)
            _, p_val = wilcoxon(a, b)
            entry["paired_vs_fixed_gated"] = {
                "delta": round(delta, 4),
                "ci95_lo": round(lo, 4),
                "ci95_hi": round(hi, 4),
                "wilcoxon_p": float(p_val),
            }
            # Also vs Official MedSegX for non_brats21 / WHO Grade IV
            a_m = pooled_arrays["FUSEvolve-Med"]
            b_m = pooled_arrays["Official MedSegX"]
            dm, lom, him = paired_bootstrap_ci(a_m, b_m)
            _, pm = wilcoxon(a_m, b_m)
            entry["paired_vs_official_medsegx"] = {
                "delta": round(dm, 4),
                "ci95_lo": round(lom, 4),
                "ci95_hi": round(him, 4),
                "wilcoxon_p": float(pm),
            }
            subgroup_results[metric_key][skey] = entry

    # Non-BraTS21 per-condition 5-seed breakdown across all 7 models
    for c in CONDS:
        c_entry: Dict[str, Any] = {}
        for name, _ in MODELS:
            seed_means = []
            for s in SEEDS:
                idx = sub_seed_idx["Non_BraTS21"][s]
                seed_means.append(float(per_seed_pts[name][s]["conds"][c][idx].mean()))
            c_entry[name] = {
                "seed_mean": round(float(np.mean(seed_means)), 4),
                "seed_std": round(float(np.std(seed_means, ddof=1)), 4),
            }
        subgroup_results["non_brats21_by_cond"][c] = c_entry

    # Metadata Usage Control (Clean vs Drop-Clinical) across all 5 seeds (N=495)
    metadata_control: Dict[str, Any] = {}
    for name, _ in MODELS:
        clean_seeds, drop_seeds, diff_seeds = [], [], []
        clean_hd_seeds, drop_hd_seeds = [], []
        clean_pool, drop_pool = [], []
        for s in SEEDS:
            c_arr = per_seed_pts[name][s]["conds"]["clean"]
            d_arr = per_seed_pts[name][s]["conds"]["drop_clinical"]
            clean_seeds.append(float(c_arr.mean()))
            drop_seeds.append(float(d_arr.mean()))
            diff_seeds.append(float(c_arr.mean() - d_arr.mean()))
            clean_hd_seeds.append(per_seed_pts[name][s]["clean_hd95"])
            drop_hd_seeds.append(per_seed_pts[name][s]["drop_clin_hd95"])
            clean_pool.append(c_arr)
            drop_pool.append(d_arr)
        cp = np.concatenate(clean_pool)
        dp = np.concatenate(drop_pool)
        delta, lo, hi = paired_bootstrap_ci(cp, dp)
        if np.allclose(cp, dp):
            p_val = 1.0
        else:
            _, p_val = wilcoxon(cp, dp)
        metadata_control[name] = {
            "clean_dice_mean": round(float(np.mean(clean_seeds)), 4),
            "clean_dice_std": round(float(np.std(clean_seeds, ddof=1)), 4),
            "drop_clin_dice_mean": round(float(np.mean(drop_seeds)), 4),
            "drop_clin_dice_std": round(float(np.std(drop_seeds, ddof=1)), 4),
            "delta_clean_minus_drop": round(delta, 4),
            "ci95_lo": round(lo, 4),
            "ci95_hi": round(hi, 4),
            "wilcoxon_p": float(p_val),
            "clean_hd95_mean": round(float(np.mean(clean_hd_seeds)), 2),
            "drop_clin_hd95_mean": round(float(np.mean(drop_hd_seeds)), 2),
        }

    payload = {
        "seeds": SEEDS,
        "pooled_total_n": 495,
        "subgroup_counts": {k: {"pooled_n": sub_pooled_counts[k], "per_seed_n": sub_seed_counts[k]} for k, _, _ in SUBGROUPS},
        "subgroups": subgroup_results,
        "metadata_control": metadata_control,
    }

    out_json = ROOT / "experiments" / "ucsf_table7_subgroups_5seed.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Render concise Markdown report
    lines = [
        "# UCSF-PDGM 5-Seed Clinical Subgroup Stratification & Metadata Control (Table 7 Pre-Extraction)",
        "",
        f"- **Sealed-test pool**: `5` seeds × `99` patients = **`495`** paired evaluations (`35/35` runs verified).",
        "- **Subgroup counts (pooled N=495)**: "
        + ", ".join(f"`{sdisp}`={sub_pooled_counts[skey]}" for skey, sdisp, _ in SUBGROUPS),
        "",
        "## 1. Clinical Subgroup Stratification — 7-Condition Mean Dice (5-Seed Mean ± Std)",
        "",
        "| Model | " + " | ".join(f"{sdisp} (n={sub_pooled_counts[skey]})" for skey, sdisp, _ in SUBGROUPS) + " |",
        "| :--- | " + " | ".join(":---:" for _ in SUBGROUPS) + " |",
    ]
    for name, _ in MODELS:
        cells = []
        for skey, _, _ in SUBGROUPS:
            m = subgroup_results["mean7"][skey]["models"][name]
            cells.append(f"{m['seed_mean']:.4f}±{m['seed_std']:.4f}")
        lines.append(f"| `{name}` | " + " | ".join(cells) + " |")

    lines += [
        "",
        "### Paired Significance (`FUSEvolve-Med` vs. `fixed_gated`, 7-Cond Mean, N=495 pooled)",
        "",
        "| Subgroup (n) | Δ Dice | 95% Bootstrap CI | Wilcoxon p | vs. Official MedSegX Δ |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for skey, sdisp, _ in SUBGROUPS:
        fg = subgroup_results["mean7"][skey]["paired_vs_fixed_gated"]
        ms = subgroup_results["mean7"][skey]["paired_vs_official_medsegx"]
        lines.append(
            f"| {sdisp} ({sub_pooled_counts[skey]}) | **{fg['delta']:+.4f}** | [{fg['ci95_lo']:+.4f}, {fg['ci95_hi']:+.4f}] | `{fg['wilcoxon_p']:.2e}` | {ms['delta']:+.4f} (p={ms['wilcoxon_p']:.2e}) |"
        )

    lines += [
        "",
        "## 2. Clinical Subgroup Stratification — Clean Dice (5-Seed Mean ± Std)",
        "",
        "| Model | " + " | ".join(f"{sdisp} (n={sub_pooled_counts[skey]})" for skey, sdisp, _ in SUBGROUPS) + " |",
        "| :--- | " + " | ".join(":---:" for _ in SUBGROUPS) + " |",
    ]
    for name, _ in MODELS:
        cells = []
        for skey, _, _ in SUBGROUPS:
            m = subgroup_results["clean"][skey]["models"][name]
            cells.append(f"{m['seed_mean']:.4f}±{m['seed_std']:.4f}")
        lines.append(f"| `{name}` | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## 3. Clinical Metadata Usage Control (`Clean` vs. `Drop-Clinical`, 5-Seed)",
        "",
        "| Model | Clean Dice | Drop-Clinical Dice | Δ (Clean − Drop) | 95% CI | Clean / Drop HD95 (mm) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, _ in MODELS:
        mc = metadata_control[name]
        lines.append(
            f"| `{name}` | {mc['clean_dice_mean']:.4f}±{mc['clean_dice_std']:.4f} | "
            f"{mc['drop_clin_dice_mean']:.4f}±{mc['drop_clin_dice_std']:.4f} | "
            f"{mc['delta_clean_minus_drop']:+.4f} | [{mc['ci95_lo']:+.4f}, {mc['ci95_hi']:+.4f}] | "
            f"{mc['clean_hd95_mean']:.2f} / {mc['drop_clin_hd95_mean']:.2f} |"
        )

    out_md = ROOT / "experiments" / "ucsf_table7_subgroups_5seed.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[SAVED] {out_json}")
    print(f"[SAVED] {out_md}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
