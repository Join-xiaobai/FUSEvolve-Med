# Patient-Level Five-Seed Split Manifests

All supervised benchmarks use leak-free **patient-level** partitions across five fixed seeds (`42`, `123`, `2026`, `777`, `999`) with dedicated `train`, `gate_val`, and sealed `test` splits. Cross-model significance tests deduplicate repeated patients across seeds to the independent unique-patient level.

## Included Manifests

- `ucsf_pdgm_splits_5seed.json`:
  - Full 495-patient UCSF-PDGM five-seed `60% / 20% / 20%` patient-level splits (`324` unique sealed-test patients across seeds).
  - Explicit `brats21_case_ids` and zero-overlap `non_brats21_case_ids` (`N = 202`) audit lists for leakage-free foundation-model reference evaluation.
- `isles2022_splits_5seed.json`:
  - Full 250-patient ISLES 2022 five-seed Random splits (`163` unique sealed-test patients across seeds) plus the cross-protocol isotropic-to-thick-slice OOD split (`N = 54` fixed thick-slice patients).
- `us_2d_splits_5seed.json`:
  - Patient-level five-seed splits for BUS-BRA (`1,875` scans) and BUS-UCLM (`683` scans) across all three continual domain arrival permutations.
- **IXI-577**: deterministic three-hospital Leave-One-Hospital-Out grouping (`Guys` / `HH` / `IOP`) handled directly in `scripts/eval_e4_ixi_loho.py`.
