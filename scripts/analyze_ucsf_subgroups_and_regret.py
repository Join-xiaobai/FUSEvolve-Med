"""Zero-GPU post-hoc analyzer for UCSF-PDGM FULL 495:
1. Policy Regret vs per-condition brute-force oracle fixed/baseline topology
2. Clinical Subgroup Stratification (WHO Grade IV/III/II, IDH wildtype/mutant, BraTS21 vs strict non_brats21)
3. Clinical Metadata Usage Control (Clean vs Drop-Clinical delta across models)

Evaluates clinical subgroup stratification and oracle topology regret on UCSF-PDGM.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fusevolve_med.metrics_ext import compute_policy_regret, compute_subgroup_breakdown

CONDS = ["clean", "drop_t1c", "drop_flair", "drop_clinical", "noise_t1c", "misalign_flair", "noise_flair"]
MODELS = [
    ("fixed_early", "ucsf_full495_fixed_early_seed{s}"),
    ("fixed_gated", "ucsf_full495_fixed_gated_seed{s}"),
    ("static_evidential", "ucsf_full495_static_evidential_seed{s}"),
    ("smmf_style", "ucsf_full495_smmf_style_seed{s}"),
    ("official_huang2025", "official_huang2025_ucsf_full495_seed{s}"),
    ("fusevolve_med", "ucsf_full495_fusevolve_med_seed{s}"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="data/ucsf_pdgm_full")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-md", type=str, default="experiments/ucsf_full495_regret_and_subgroups_seed42.md")
    args = parser.parse_args()

    data_root = PROJECT_ROOT / args.data_root
    splits = json.loads((data_root / "splits" / "splits_5seed.json").read_text(encoding="utf-8"))
    test_ids: List[str] = list(splits["random_seeds"][str(args.seed)]["test"])
    case_list = splits["cases"]
    case_meta: Dict[str, Dict[str, Any]] = {c["case_id"]: c for c in case_list}

    runs_root = PROJECT_ROOT / "experiments" / "runs"
    loaded: Dict[str, Dict[str, Any]] = {}
    for label, tmpl in MODELS:
        fp = runs_root / tmpl.format(s=args.seed) / "metrics.json"
        if fp.exists():
            loaded[label] = json.loads(fp.read_text(encoding="utf-8"))["test"]

    if not loaded:
        raise SystemExit("No completed metrics.json found.")

    # 1. Policy Regret vs per-condition oracle among fixed/non-evolving baselines
    model_cond_scores = {
        m: {c: float(d[c]["dice_mean"]) for c in CONDS if c in d}
        for m, d in loaded.items()
    }
    oracle_cands = [m for m in ["fixed_early", "fixed_gated", "static_evidential", "smmf_style"] if m in loaded]
    regret = compute_policy_regret(model_cond_scores, CONDS, oracle_cands)

    # 2. Clinical Subgroup Stratification on Clean & 7-Cond Mean Dice
    subgroups_clean: Dict[str, Dict[str, Any]] = {}
    subgroups_mean7: Dict[str, Dict[str, Any]] = {}
    for label, d in loaded.items():
        if "clean" in d and "patient_dices" in d["clean"] and len(d["clean"]["patient_dices"]) == len(test_ids):
            cids = d["clean"].get("case_ids", test_ids)
            subgroups_clean[label] = compute_subgroup_breakdown(d["clean"]["patient_dices"], cids, case_meta)
            avail_conds = [c for c in CONDS if c in d and len(d[c].get("patient_dices", [])) == len(test_ids)]
            if avail_conds:
                mean_per_pt = np.mean([np.array(d[c]["patient_dices"]) for c in avail_conds], axis=0)
                subgroups_mean7[label] = compute_subgroup_breakdown(mean_per_pt.tolist(), cids, case_meta)

    # 3. Render Markdown report
    lines = [
        f"# UCSF-PDGM FULL 495 (seed={args.seed}, N={len(test_ids)}) — Policy Regret, Metadata Control & Clinical Subgroups",
        "",
        "## 1. Topology Policy Regret (vs. Per-Condition Brute-Force Oracle Baseline)",
        f"- **Oracle Candidate Pool**: `{', '.join(oracle_cands)}`",
        "- **Per-Condition Oracle**: "
        + ", ".join(
            f"`{c}`={v['score']:.4f} ({v['best_candidate']})"
            for c, v in regret["oracle_per_condition"].items()
        ),
        "",
        "| Model | Mean Clipped Regret ↓ | Mean Signed Regret ↓ (neg = beats oracle) | Clean | Drop-T1c | Drop-FLAIR | Drop-Clin | Noise-T1c | Misalign-FLAIR | Noise-FLAIR |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label in loaded.keys():
        r = regret["models"][label]
        signed = r["per_condition_signed"]
        cells = [f"{signed[c]:+.4f}" if c in signed else "—" for c in CONDS]
        lines.append(
            f"| `{label}` | **{r['mean_regret_clipped']:.4f}** | **{r['mean_regret_signed']:+.4f}** | "
            + " | ".join(cells)
            + " |"
        )

    lines += [
        "",
        "## 2. Clinical Metadata Usage Control (`Clean` vs. `Drop-Clinical`, per CIDeR Sec. 5.5.1)",
        "",
        "| Model | Clean Dice | Drop-Clinical Dice | ΔDice (Clinical Gain) | Clean HD95 | Drop-Clin HD95 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, d in loaded.items():
        if "clean" in d and "drop_clinical" in d:
            c_d = float(d["clean"]["dice_mean"])
            dc_d = float(d["drop_clinical"]["dice_mean"])
            c_h = float(d["clean"]["hd95_mean"])
            dc_h = float(d["drop_clinical"]["hd95_mean"])
            lines.append(f"| `{label}` | {c_d:.4f} | {dc_d:.4f} | **{c_d - dc_d:+.4f}** | {c_h:.2f} | {dc_h:.2f} |")

    lines += [
        "",
        "## 3. Clinical Subgroup Stratification — 7-Condition Mean Dice (per MDF Sec. 4.4.5)",
        "",
    ]
    sub_keys = [
        ("WHO_Grade_4", "Grade IV"),
        ("WHO_Grade_3", "Grade III"),
        ("WHO_Grade_2", "Grade II"),
        ("IDH_wildtype", "IDH-wt"),
        ("IDH_mutant", "IDH-mut"),
        ("BraTS21_overlap", "BraTS21 Ovl"),
        ("Non_BraTS21_zero_overlap", "Non-BraTS21 (0-Ovl)"),
    ]
    sample_sub = next(iter(subgroups_mean7.values()), {})
    hdr = "| Model | " + " | ".join(f"{disp} (n={sample_sub.get(k, {}).get('n', 0)})" for k, disp in sub_keys) + " |"
    sep = "| :--- | " + " | ".join(":---:" for _ in sub_keys) + " |"
    lines += [hdr, sep]
    for label, sg in subgroups_mean7.items():
        vals = [f"{sg[k]['mean']:.4f}" if sg[k]["mean"] is not None else "—" for k, _ in sub_keys]
        lines.append(f"| `{label}` | " + " | ".join(vals) + " |")

    lines += [
        "",
        "## 4. Clinical Subgroup Stratification — Clean Dice",
        "",
        hdr,
        sep,
    ]
    for label, sg in subgroups_clean.items():
        vals = [f"{sg[k]['mean']:.4f}" if sg[k]["mean"] is not None else "—" for k, _ in sub_keys]
        lines.append(f"| `{label}` | " + " | ".join(vals) + " |")

    out_path = PROJECT_ROOT / args.out_md
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote Policy Regret & Subgroup Report -> {out_path}")
    print("\n".join(lines[:32]))


if __name__ == "__main__":
    main()
