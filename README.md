# FUSEvolve-Med

**Reliability- and Conflict-Driven Autonomous Evolution of Multimodal Fusion Topologies for Adaptive Medical Image Segmentation**

FUSEvolve-Med is a PyTorch framework for trustworthy, self-evolving multimodal medical image fusion. Rather than relying on static fusion graphs or scalar gating, FUSEvolve-Med extracts label-free physical and evidential control signals at test time to dynamically select pairwise fusion operators, and governs continual cross-scanner adaptation with a constrained statistical validation gate.

---

## Core Components

1. **Label-Free Physical–Evidential Profiler (`src/fusevolve_med/profiler.py`, `src/fusevolve_med/evidential.py`)**
   - Estimates per-modality contextual reliability $r_i \in [0, 1]$ and Dempster–Shafer evidential belief/uncertainty $(b_i, u_i)$.
   - Computes pairwise conflict mass $K_{ij}$, expected epistemic uncertainty reduction $\Delta u_{ij}$, and **low-pass structural spatial alignment $A_{ij}$** that disentangles additive sensor noise from geometric misregistration without test-time labels.
2. **Differentiable Five-Operator Sparse Topology Controller (`src/fusevolve_med/operators.py`, `src/fusevolve_med/topology_controller.py`, `src/fusevolve_med/seg3d.py`)**
   - Dynamically routes every modality pair $(i, j)$ across five specialized operators:
     - `Prune` (compute-saving edge isolation under missing/noisy modalities),
     - `Spatial Cross-Attention` (dense voxel-wise feature interaction),
     - `Reliability-Gated Fusion` (noise- and misregistration-tolerant gated transfer),
     - `Non-Spatial Semantic Prompt` (heterogeneous imaging–tabular clinical conditioning),
     - `Conflict-Damped Evidential Fusion` (uncertainty-calibrated belief combination).
   - Incorporates scale-aware soft reliability flooring to protect irreplaceable diagnostic contrast/diffusion sequences.
3. **Constrained Statistical Validation Gate (`src/fusevolve_med/evolution_gate.py`, `scripts/train_us_continual.py`)**
   - Governs non-destructive `Reuse`, `Adapt`, `Rewire`, and autonomous `Rewire-to-Expand` escalation (task-ID-free multimodal prototype-routed residual branches) across sequential deployments.
   - Enforces paired bootstrap primary-metric gains alongside calibration (ECE), selective-risk (AURC), forgetting (BWT), and latency/FLOPs guards, triggering zero-damage rollback on corrupted/poisoned batches.

---

## Key Benchmark Summary (Five-Seed Sealed Evaluation)

| Benchmark | Protocol / Task | Key FUSEvolve-Med Metrics |
| :--- | :--- | :--- |
| **UCSF-PDGM** ($N=495$) | 3D multi-sequence MRI (`T1/T1c/T2/FLAIR`) + clinical metadata across 7 clean/degraded regimes | 7-regime Dice **0.7611**, 5-seed Clean ECE **0.0057** (7-regime **0.0087**), AURC **0.0011**, **56.3%** degraded fusion-graph FLOPs reduction, **100.0%** `Noise-T1c` pruning |
| **ISLES 2022** ($N=250$) | 3D multi-center stroke MRI (`DWI/ADC/FLAIR`), 5-seed Random ($N=250$) & thick-slice OOD ($n=54$) | Random 6-regime Dice **0.6039** ($p \le 1.33 \times 10^{-6}$ vs. all unified baselines), `Drop-DWI` **0.4773**, HD95 **22.70 mm**, AURC **0.0005**; OOD `Drop-DWI` **0.5532** & AURC **0.0003** |
| **BUS-BRA / BUS-UCLM** | 4-stage continual cross-scanner 2D ultrasound (3 domain orders $\times$ 5 seeds, source-free Mode A) | Post-pollution AP **0.6984**, AF **0.0076**, **15/15 (100%)** zero-damage poisoned-batch rollbacks; outperforms `w/o Rewire-to-Expand` ($p = 0.0143$) and bounded replay Mode B on 7/7 metrics |
| **IXI** ($N=577$) | Unlabeled 3-hospital (`Guys/HH/IOP`) Leave-One-Hospital-Out profiler audit | Label-free noise detection & noise-vs.-misalignment disentanglement across unseen scanners |

---

## Repository Structure

```text
FUSEvolve-Med/
├── configs/
│   └── datasets.yaml                         # Public dataset manifest (DOIs, CC licenses, split protocols)
├── splits/
│   ├── README.md                             # Five-seed patient-level split documentation
│   └── ucsf_pdgm_splits_5seed.json           # UCSF-PDGM 5-seed splits + 202 zero-overlap non_brats21 IDs
├── src/fusevolve_med/
│   ├── __init__.py
│   ├── evidential.py                         # Dempster-Shafer belief ops, discounting, ECE & AURC
│   ├── profiler.py                           # Label-free reliability & low-pass structural alignment profiler
│   ├── operators.py                          # Five-operator multimodal fusion bank
│   ├── topology_controller.py                # Differentiable sparse topology controller
│   ├── evolution_gate.py                     # Constrained Statistical Validation Gate & rollback logic
│   ├── model.py                              # General multimodal FUSEvolveMedModel (imaging + tabular)
│   ├── seg3d.py                              # 3D multimodal segmentation backbone & unified baselines
│   └── metrics_ext.py                        # Extended segmentation metrics (HD95 / Lesion F1 utilities)
├── scripts/
│   ├── verify_prototype.py                   # Fast CPU end-to-end invariant verification (< 3 s)
│   ├── download_*.py                         # Public dataset downloaders (configurable HF_ENDPOINT)
│   ├── prepare_*.py                          # Preprocessing & deterministic 5-seed split builders
│   ├── train_ucsf_pdgm.py                    # UCSF-PDGM training, 7-regime eval, and ablation runner
│   ├── train_gate0_isles2022.py              # ISLES 2022 Random & thick-slice OOD runner
│   ├── train_us_continual.py                 # 4-stage continual ultrasound runner (Mode A / B / baselines)
│   ├── eval_e4_ixi_loho.py                   # IXI-577 Leave-One-Hospital-Out profiler audit
│   ├── eval_lpf_alignment_validation.py      # Low-pass alignment physical validation across IXI & ISLES
│   ├── eval_ucsf_lpf_zeroshot.py             # Zero-shot unseen-noise & elastic/rigid misalignment audit
│   ├── eval_ucsf_calibration_fg_classwise.py # Foreground-ROI and per-class 15-bin ECE & AURC audit
│   ├── eval_us_continual_safety.py           # 5-seed continual-learning safety stress suite (8 scenarios)
│   ├── train_official_huang2025_ucsf.py      # External reference track: Deep Evidential Fusion wrapper
│   ├── eval_official_medsegx_ucsf.py         # External reference track: MedSegX wrapper
│   ├── extract_e5_ucsf_interpret.py          # Pairwise operator & reliability interpretability extraction
│   ├── extract_fig4_trust_pareto.py          # 15-bin calibration, FlopCounterMode FLOPs & latency Pareto
│   ├── export_fig7_qualitative.py            # Qualitative segmentation & boundary uncertainty slice export
│   ├── analyze_ucsf_subgroups_and_regret.py  # Clinical subgroup stratification & topology regret audit
│   ├── summarize_ucsf_table4.py              # 5-seed UCSF-PDGM summary & paired bootstrap significance
│   ├── summarize_ucsf_subgroups_table7.py    # 5-seed clinical subgroup & metadata control summary
│   └── reproduce_benchmarks.sh               # Command reference for reproducing all benchmark tracks
├── tests/
│   └── test_core_invariants.py               # Unittest/pytest verification suite
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Installation & Quick Verification

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Run the CPU invariant checks and unit tests (completes in a few seconds without GPUs or external datasets):

```bash
python scripts/verify_prototype.py
python -m unittest discover -s tests -v
```

---

## Dataset Preparation

All four benchmarks are publicly accessible under Creative Commons licenses (full URLs and DOIs are cataloged in `configs/datasets.yaml`):

- **UCSF-PDGM**: TCIA (`https://doi.org/10.7937/tcia.bdgf-8v37`, CC BY 4.0)
- **ISLES 2022**: Zenodo (`https://doi.org/10.5281/zenodo.7153326`, CC BY 4.0)
- **BUS-BRA**: Zenodo (`https://doi.org/10.5281/zenodo.8231412`, CC BY 4.0)
- **BUS-UCLM**: Mendeley Data (`https://doi.org/10.17632/7fvgj4jsp7.3`, CC BY 4.0)
- **IXI**: Imperial College London (`https://brain-development.org/ixi-dataset/`, CC BY-SA 3.0)

Optional mirror support: download scripts default to official repositories and `https://huggingface.co`; set `HF_ENDPOINT` if using a regional mirror.

```bash
# 1. UCSF-PDGM preprocessing (1.5 mm isotropic + 5-seed splits)
python scripts/prepare_ucsf_pdgm.py --raw-dir data/ucsf_pdgm_full/raw --out-dir data/ucsf_pdgm_full --spacing 1.5

# 2. ISLES 2022 download & preprocessing (1.5 mm isotropic + 5-seed Random & OOD splits)
python scripts/download_isles2022.py
python scripts/prepare_isles2022.py --iso-mm 1.5 --out-subdir preprocessed_1p5mm --splits-name splits_5seed.json --five-seeds

# 3. BUS-BRA & BUS-UCLM preprocessing (256x256 + 5-seed patient splits)
python scripts/prepare_us_2d.py --project-root . --size 256

# 4. IXI-577 download & integrity audit
python scripts/download_ixi.py
```

---

## Reproducing Experiments

See `scripts/reproduce_benchmarks.sh` for the complete multi-seed sweep commands. Minimal single-seed examples:

```bash
# UCSF-PDGM (5-modality 3D MRI + clinical metadata, 7 evaluation regimes)
python scripts/train_ucsf_pdgm.py \
  --mode fusevolve_med --seed 42 --epochs 150 --batch-size 4 --lr 1e-3 \
  --base-ch 16 --data-root data/ucsf_pdgm_full --no-amp \
  --run-name ucsf_full495_fusevolve_med_seed42

# ISLES 2022 (Random or thick-slice OOD split, 6 evaluation regimes)
python scripts/train_gate0_isles2022.py \
  --mode fusevolve_med --split-type random --seed 42 --epochs 100 \
  --batch-size 4 --lr 1e-3 --base-ch 16 \
  --data-subdir preprocessed_1p5mm --splits-file splits_5seed.json \
  --spacing-mm 1.5 --patch-size 80,80,48 --no-amp \
  --run-name isles_fullres1p5_random_fusevolve_med_seed42

# 4-stage continual breast ultrasound (source-free Mode A)
python scripts/train_us_continual.py \
  --method fusevolve_mode_a --order order1 --seed 42 --epochs-per-stage 20 \
  --run-name us2d_fusevolve_mode_a_order1_seed42

# IXI-577 Leave-One-Hospital-Out label-free profiler audit
python scripts/eval_e4_ixi_loho.py --data-root data/ixi --seed 42 --run-name e4_ixi_577_loho
```

### External Reference Baselines

Third-party reference implementations are kept outside this repository to respect upstream licenses. To reproduce the external reference tracks, clone the upstream repositories under `external_baselines/`:

- `external_baselines/huang2025_deep_evidential_fusion` (upstream `iWeisskohl/Deep-evidential-fusion`) -> run `scripts/train_official_huang2025_ucsf.py`
- `external_baselines/medsegx_nbe2026` (upstream `MedSegX` + official SAM ViT-B / MedSegX weights) -> run `scripts/eval_official_medsegx_ucsf.py`

---

## License

This project is released under the [MIT License](LICENSE).
