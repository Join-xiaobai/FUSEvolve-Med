# Patient-Level Five-Seed Split Manifests

All supervised benchmarks use leak-free **patient-level** partitions across five fixed seeds (`42`, `123`, `2026`, `777`, `999`) with dedicated `train`, `gate_val`, and sealed `test` splits.

## Included Manifest

- `ucsf_pdgm_splits_5seed.json`:
  - Full 495-patient UCSF-PDGM five-seed `60% / 20% / 20%` patient-level splits.
  - Explicit `brats21_case_ids` and zero-overlap `non_brats21_case_ids` (`N = 202`) audit lists for leakage-free foundation-model reference evaluation.

## Deterministic Split Regeneration

The remaining split manifests are deterministically regenerated from the exact NumPy RNG seeds (`42, 123, 2026, 777, 999`) during dataset preprocessing:

- **ISLES 2022** (`Random` 5-seed + `iso2mm -> thickslice` OOD):
  ```bash
  python scripts/prepare_isles2022.py --iso-mm 1.5 --out-subdir preprocessed_1p5mm --splits-name splits_5seed.json --five-seeds
  ```
- **BUS-BRA & BUS-UCLM** (5-seed patient-level splits across 3 domain permutations):
  ```bash
  python scripts/prepare_us_2d.py --project-root . --size 256
  ```
- **IXI-577** (deterministic 3-hospital Leave-One-Hospital-Out grouping `Guys` / `HH` / `IOP`):
  Handled directly inside `scripts/eval_e4_ixi_loho.py`.
