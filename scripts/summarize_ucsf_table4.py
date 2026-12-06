#!/usr/bin/env python3
"""Comprehensive 5-seed UCSF-PDGM sealed-test Table 4, statistical significance,
Policy Regret, clinical subgroups, and 10-edge topology/profiler aggregator."""

from __future__ import annotations

import json
import pathlib
from typing import Any, Dict, List

import numpy as np
from scipy.stats import wilcoxon

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS = ROOT / "experiments" / "runs"
SEEDS = [42, 123, 2026, 777, 999]
CONDS = ["clean", "drop_t1c", "drop_flair", "drop_clinical", "noise_t1c", "misalign_flair", "noise_flair"]

MODELS = [
    ("Official Huang2025", "official_huang2025_ucsf_full495_seed{s}"),
    ("Official MedSegX", "official_medsegx_ucsf_full495_seed{s}"),
    ("fixed_early", "ucsf_full495_fixed_early_seed{s}"),
    ("fixed_gated", "ucsf_full495_fixed_gated_seed{s}"),
    ("static_evidential", "ucsf_full495_static_evidential_seed{s}"),
    ("smmf_style", "ucsf_full495_smmf_style_seed{s}"),
    ("FUSEvolve-Med", "ucsf_full495_v243_fusevolve_med_seed{s}"),
]


def get_tm(d: Dict[str, Any]) -> Dict[str, Any]:
    for k in ("test", "test_metrics", "sealed_test", "results"):
        if k in d and isinstance(d[k], dict) and "clean" in d[k]:
            return d[k]
    return d


def get_d(e: Dict[str, Any]) -> float:
    return float(e.get("dice_mean", e.get("mean_dice", e.get("dice"))))


def get_hd(e: Dict[str, Any]) -> float:
    return float(e.get("hd95_mean", e.get("mean_hd95", e.get("hd95"))))


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 2026) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    diff = a - b
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def main() -> None:
    splits = json.loads((ROOT / "data/ucsf_pdgm_full/splits/splits_5seed.json").read_text(encoding="utf-8"))
    case_meta = {c["case_id"]: c for c in splits["cases"]}
    sample_meta = next(iter(case_meta.values()))
    print("case_meta keys:", list(sample_meta.keys()))
    print("sample_meta:", sample_meta)

    print("\n=== 1. EXACT PARAMETER COUNTS ===")
    for name, tmpl in MODELS:
        d = json.loads((RUNS / tmpl.format(s=42) / "metrics.json").read_text(encoding="utf-8"))
        pinfo = {k: d[k] for k in d if "param" in k.lower()}
        print(f"{name:20s}: {pinfo}")

    # Collect per-seed and per-patient arrays
    seed_stats: Dict[str, Dict[str, List[float]]] = {}
    pt_stats: Dict[str, Dict[str, Dict[str, float]]] = {}  # model -> cond -> {cid: dice} (first or per-seed tuple)
    pt_lists: Dict[str, Dict[str, List[float]]] = {}
    pt_cids: Dict[str, List[str]] = {}

    for name, tmpl in MODELS:
        seed_stats[name] = {c: [] for c in CONDS}
        seed_stats[name].update({
            "mean7": [], "hd95_7": [], "hd95_clean": [], "ece_clean": [], "aurc_7": [], "ece_7": []
        })
        pt_lists[name] = {c: [] for c in CONDS}
        pt_cids[name] = []
        for s in SEEDS:
            d = json.loads((RUNS / tmpl.format(s=s) / "metrics.json").read_text(encoding="utf-8"))
            tm = get_tm(d)
            cids = tm["clean"].get("case_ids", splits["random_seeds"][str(s)]["test"])
            pt_cids[name].extend(cids)
            cvals, chds, caurcs, ceces = [], [], [], []
            for c in CONDS:
                e = tm.get(c, tm["clean"] if c == "drop_clinical" else None)
                seed_stats[name][c].append(get_d(e))
                cvals.append(get_d(e))
                chds.append(get_hd(e))
                caurcs.append(float(e["aurc"]))
                ceces.append(float(e["ece"]))
                if "patient_dices" in e:
                    pt_lists[name][c].extend([float(x) for x in e["patient_dices"]])
            seed_stats[name]["mean7"].append(float(np.mean(cvals)))
            seed_stats[name]["hd95_7"].append(float(np.mean(chds)))
            seed_stats[name]["hd95_clean"].append(get_hd(tm["clean"]))
            seed_stats[name]["ece_clean"].append(float(tm["clean"]["ece"]))
            seed_stats[name]["ece_7"].append(float(np.mean(ceces)))
            seed_stats[name]["aurc_7"].append(float(np.mean(caurcs)))

    # 2. Check non_brats21 breakdown for Official MedSegX AND FUSEvolve-Med
    print("\n=== 2. TABLE 4 EXACT 5-SEED MEAN ± STD (ddof=1) ===")
    for name, _ in MODELS:
        sd = seed_stats[name]
        row = " | ".join(f"{np.mean(sd[c]):.4f}±{np.std(sd[c], ddof=1):.4f}" for c in CONDS)
        print(
            f"{name:18s} | {row} || "
            f"7M={np.mean(sd['mean7']):.4f}±{np.std(sd['mean7'], ddof=1):.4f} | "
            f"HD95={np.mean(sd['hd95_7']):.2f}±{np.std(sd['hd95_7'], ddof=1):.2f} | "
            f"ECE={np.mean(sd['ece_clean']):.4f}±{np.std(sd['ece_clean'], ddof=1):.4f} | "
            f"AURC={np.mean(sd['aurc_7']):.4f}±{np.std(sd['aurc_7'], ddof=1):.4f}"
        )

    # MedSegX non_brats21 check
    print("\n=== 3. MEDSEGX & FUSEVOLVE-MED ZERO-OVERLAP (non_brats21) 5-SEED ===")
    for target_name, tmpl in [
        ("Official MedSegX", "official_medsegx_ucsf_full495_seed{s}"),
        ("Official Huang2025", "official_huang2025_ucsf_full495_seed{s}"),
        ("FUSEvolve-Med", "ucsf_full495_v243_fusevolve_med_seed{s}"),
        ("fixed_gated", "ucsf_full495_fixed_gated_seed{s}"),
    ]:
        nb_seed = {c: [] for c in CONDS}
        nb_mean7 = []
        nb_counts = []
        for s in SEEDS:
            d = json.loads((RUNS / tmpl.format(s=s) / "metrics.json").read_text(encoding="utf-8"))
            tm = get_tm(d)
            cids = tm["clean"].get("case_ids", splits["random_seeds"][str(s)]["test"])
            idx = [i for i, cid in enumerate(cids) if not bool(case_meta[cid].get("brats21_id"))]
            nb_counts.append(len(idx))
            cvals = []
            for c in CONDS:
                e = tm.get(c, tm["clean"] if c == "drop_clinical" else None)
                if "patient_dices" in e and len(e["patient_dices"]) == len(cids):
                    v = float(np.mean([e["patient_dices"][i] for i in idx]))
                    nb_seed[c].append(v)
                    cvals.append(v)
            if cvals:
                nb_mean7.append(float(np.mean(cvals)))
        if nb_mean7:
            row = " | ".join(f"{np.mean(nb_seed[c]):.4f}±{np.std(nb_seed[c], ddof=1):.4f}" for c in CONDS)
            print(f"{target_name:18s} (non_brats21 n/seed={nb_counts}) | {row} || 7M={np.mean(nb_mean7):.4f}±{np.std(nb_mean7, ddof=1):.4f}")
        else:
            print(f"{target_name:18s}: no patient_dices found")

    # 4. Paired Wilcoxon & 1000-Bootstrap significance (N=495 patient-level & N=5 seed-level) vs strongest unified baseline (fixed_gated) & all unified baselines
    print("\n=== 4. PAIRED SIGNIFICANCE: FUSEvolve-Med vs UNIFIED BASELINES (N=495 pooled sealed-test patients) ===")
    ours_pt = {c: np.array(pt_lists["FUSEvolve-Med"][c]) for c in CONDS}
    ours_m7 = np.mean([ours_pt[c] for c in CONDS], axis=0)
    for base in ["fixed_gated", "smmf_style", "static_evidential", "fixed_early", "Official Huang2025"]:
        if len(pt_lists[base]["clean"]) != len(ours_m7):
            print(f"vs {base:18s}: len mismatch ({len(pt_lists[base]['clean'])} vs {len(ours_m7)})")
            continue
        base_m7 = np.mean([np.array(pt_lists[base][c]) for c in CONDS], axis=0)
        delta, lo, hi = paired_bootstrap_ci(ours_m7, base_m7)
        _, p_m7 = wilcoxon(ours_m7, base_m7)
        c_delta, c_lo, c_hi = paired_bootstrap_ci(ours_pt["clean"], np.array(pt_lists[base]["clean"]))
        _, p_c = wilcoxon(ours_pt["clean"], np.array(pt_lists[base]["clean"]))
        print(
            f"vs {base:18s} | 7-Cond Δ={delta:+.4f} 95%CI[{lo:+.4f},{hi:+.4f}] p={p_m7:.2e} | "
            f"Clean Δ={c_delta:+.4f} 95%CI[{c_lo:+.4f},{c_hi:+.4f}] p={p_c:.2e}"
        )

    print("\n--- Per-condition paired Wilcoxon vs fixed_gated (N=495) ---")
    for c in CONDS:
        a = ours_pt[c]
        b = np.array(pt_lists["fixed_gated"][c])
        delta, lo, hi = paired_bootstrap_ci(a, b)
        _, p = wilcoxon(a, b)
        print(f"  {c:15s}: Δ={delta:+.4f} 95%CI[{lo:+.4f},{hi:+.4f}] p={p:.2e}")

    # 5. Policy Regret across 5 seeds vs per-condition oracle among the 4 unified baselines
    print("\n=== 5. 5-SEED POLICY REGRET (vs Per-Condition Oracle of 4 Unified Baselines) ===")
    unified_pool = ["fixed_early", "fixed_gated", "static_evidential", "smmf_style"]
    for name in unified_pool + ["Official Huang2025", "FUSEvolve-Med"]:
        clipped_seeds, signed_seeds = [], []
        for si in range(len(SEEDS)):
            reg_c, reg_s = [], []
            for c in CONDS:
                oracle = max(seed_stats[u][c][si] for u in unified_pool)
                diff = oracle - seed_stats[name][c][si]
                reg_c.append(max(0.0, diff))
                reg_s.append(diff)
            clipped_seeds.append(np.mean(reg_c))
            signed_seeds.append(np.mean(reg_s))
        print(
            f"{name:18s} | Clipped Regret={np.mean(clipped_seeds):.4f}±{np.std(clipped_seeds, ddof=1):.4f} | "
            f"Signed Regret={np.mean(signed_seeds):+.4f}±{np.std(signed_seeds, ddof=1):.4f}"
        )

    # 6. Clinical Subgroup Stratification across all 5 seeds (N=495 pooled)
    print("\n=== 6. CLINICAL SUBGROUP STRATIFICATION (5-SEED POOLED N=495, 7-COND MEAN & CLEAN) ===")
    cids_all = pt_cids["FUSEvolve-Med"]
    sub_defs = [
        ("WHO_Grade_4", lambda m: int(m.get("who_grade", 0)) == 4),
        ("WHO_Grade_3", lambda m: int(m.get("who_grade", 0)) == 3),
        ("WHO_Grade_2", lambda m: int(m.get("who_grade", 0)) == 2),
        ("IDH_wildtype", lambda m: str(m.get("idh", "")).lower() == "wildtype"),
        ("IDH_mutant", lambda m: str(m.get("idh", "")).lower() != "wildtype"),
        ("BraTS21_overlap", lambda m: bool(m.get("brats21_id"))),
        ("Non_BraTS21", lambda m: not bool(m.get("brats21_id"))),
    ]
    sub_indices = {
        sname: [i for i, cid in enumerate(cids_all) if fn(case_meta[cid])]
        for sname, fn in sub_defs
    }
    print("Subgroup counts (N=495 pooled):", {k: len(v) for k, v in sub_indices.items()})
    for metric_tag, fn_arr in [
        ("7-Cond Mean", lambda m: np.mean([np.array(pt_lists[m][c]) for c in CONDS], axis=0)),
        ("Clean Dice", lambda m: np.array(pt_lists[m]["clean"])),
    ]:
        print(f"\n  [{metric_tag}]")
        for m in ["Official MedSegX", "Official Huang2025", "fixed_early", "fixed_gated", "static_evidential", "smmf_style", "FUSEvolve-Med"]:
            if len(pt_lists[m]["clean"]) != len(cids_all):
                continue
            arr = fn_arr(m)
            vals = " | ".join(
                f"{k}={arr[idx].mean():.4f}" if idx else f"{k}=NA"
                for k, idx in sub_indices.items()
            )
            print(f"    {m:18s}: {vals}")

    # 7. 5-Seed Aggregated 10-Edge Topology Histogram & Profiler Disentanglement (N=495)
    print("\n=== 7. 5-SEED AGGREGATED 10-EDGE TOPOLOGY & PROFILER (N=495) ===")
    edges_order = [
        "t1<->t1c", "t1<->t2", "t1<->flair", "t1c<->t2", "t1c<->flair", "t2<->flair",
        "t1<->clinical", "t1c<->clinical", "t2<->clinical", "flair<->clinical",
    ]
    ops_order = ["spatial_cross_attn", "reliability_gated", "evidential_late", "semantic_prompt", "prune"]
    agg_topo: Dict[str, Dict[str, Dict[str, int]]] = {}
    agg_prof: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    for c in CONDS:
        agg_topo[c] = {e: {op: 0 for op in ops_order} for e in edges_order}
        agg_prof[c] = {"reliability": {}, "alignment": {}}
        for s in SEEDS:
            d = json.loads((RUNS / f"ucsf_full495_v243_fusevolve_med_seed{s}" / "metrics.json").read_text(encoding="utf-8"))
            tm = d["test"][c]
            th = tm.get("topology_hist", {})
            for e in edges_order:
                if e in th:
                    for op, cnt in th[e].items():
                        agg_topo[c][e][op] = agg_topo[c][e].get(op, 0) + int(cnt)
                else:
                    # Missing modality => edge pruned
                    agg_topo[c][e]["prune"] += len(tm.get("patient_dices", []))
            ps = tm.get("profiler_stats", {})
            for kind in ("reliability", "alignment"):
                for k, v in ps.get(kind, {}).items():
                    agg_prof[c][kind].setdefault(k, []).append(float(v))

    for c in ["clean", "noise_t1c", "misalign_flair", "drop_t1c", "noise_flair", "drop_clinical"]:
        print(f"\n  Condition: {c}")
        rel_str = ", ".join(f"{k}={np.mean(v):.4f}" for k, v in agg_prof[c]["reliability"].items())
        print(f"    Reliability: {rel_str}")
        for e in edges_order:
            tot = sum(agg_topo[c][e].values())
            pcts = {op: 100.0 * agg_topo[c][e][op] / max(tot, 1) for op in ops_order if agg_topo[c][e][op] > 0}
            pstr = ", ".join(f"{op}:{v:.1f}%" for op, v in sorted(pcts.items(), key=lambda x: -x[1]))
            print(f"    {e:16s}: {pstr}")

    # Save structured 5-seed summary JSON
    out_json = ROOT / "experiments" / "ucsf_table4_5seed_summary.json"
    out_json.write_text(json.dumps({
        "seeds": SEEDS,
        "seed_stats": seed_stats,
        "agg_topo_495": agg_topo,
        "agg_prof_mean": {
            c: {kind: {k: float(np.mean(v)) for k, v in agg_prof[c][kind].items()} for kind in ("reliability", "alignment")}
            for c in CONDS
        },
    }, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_json}")


if __name__ == "__main__":
    main()
