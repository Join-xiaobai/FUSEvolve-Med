#!/usr/bin/env bash
set -euo pipefail

# Reference reproduction commands for all FUSEvolve-Med benchmark tracks.
# Run individual sections as needed after downloading and preprocessing datasets.

SEEDS=(42 123 2026 777 999)
MODES=(fixed_early fixed_gated fixed_cross_attn static_evidential fusevolve_med)

echo "[0] CPU core invariant verification"
python3 scripts/verify_prototype.py

cat <<'EOF'

# ==============================================================================
# 1. UCSF-PDGM (3D Multi-Sequence Glioma MRI + Clinical Tabular Fusion)
# ==============================================================================
# Preprocess raw NIfTI volumes to 1.5 mm isotropic + 5-seed splits:
#   python3 scripts/prepare_ucsf_pdgm.py --raw-dir data/ucsf_pdgm_full/raw --out-dir data/ucsf_pdgm_full --spacing 1.5
#
# Train & evaluate all unified models across 5 seeds:
#   for mode in fixed_early fixed_gated fixed_cross_attn static_evidential fusevolve_med; do
#     for seed in 42 123 2026 777 999; do
#       python3 scripts/train_ucsf_pdgm.py \
#         --mode "$mode" --seed "$seed" --epochs 150 --batch-size 4 --lr 1e-3 \
#         --base-ch 16 --data-root data/ucsf_pdgm_full --no-amp \
#         --run-name "ucsf_full495_${mode}_seed${seed}"
#     done
#   done
#
# Key ablations (seed=42):
#   --no-topology                       (w/o Topology Controller)
#   --no-lpf                            (w/o Low-Pass Alignment A_ij)
#   --no-semantic-prompt                (w/o Semantic Prompt Operator)
#   --rel-floor 0.0                     (w/o Soft Reliability Flooring)
#   --conflict-damping 0.0              (w/o Conflict Damping)
#   --sparsity-weight 0.0               (w/o Sparsity Penalty)
#   --rel-cal-weight 0.0                (w/o Reliability Calibration Loss)
#   --kl-weight 0.0                     (w/o Evidential KL Regularizer)
#   --aux-mod-weight 0.0                (w/o Auxiliary Modality Supervision)
#   --clinical-mode none                (Imaging Only)
#   --clinical-mode early_concat        (Early Tabular Broadcast)

# ==============================================================================
# 2. ISLES 2022 (3D Acute Stroke MRI: Random 5-Seed + Thick-Slice OOD)
# ==============================================================================
# Preprocess to 1.5 mm isotropic + 5-seed splits:
#   python3 scripts/prepare_isles2022.py --iso-mm 1.5 --out-subdir preprocessed_1p5mm --splits-name splits_5seed.json --five-seeds
#
# Train & evaluate Random and OOD splits across 5 seeds:
#   for split in random ood; do
#     for mode in fixed_early fixed_gated fixed_cross_attn static_evidential fusevolve_med; do
#       for seed in 42 123 2026 777 999; do
#         python3 scripts/train_gate0_isles2022.py \
#           --mode "$mode" --split-type "$split" --seed "$seed" --epochs 100 \
#           --batch-size 4 --lr 1e-3 --base-ch 16 \
#           --data-subdir preprocessed_1p5mm --splits-file splits_5seed.json \
#           --spacing-mm 1.5 --patch-size 80,80,48 --no-amp \
#           --run-name "isles_fullres1p5_${split}_${mode}_seed${seed}"
#       done
#     done
#   done

# ==============================================================================
# 3. BUS-BRA / BUS-UCLM (4-Stage Continual Cross-Scanner Ultrasound)
# ==============================================================================
# Preprocess 256x256 arrays + 5-seed splits:
#   python3 scripts/prepare_us_2d.py --project-root . --size 256
#
# Run all methods across 3 domain permutations x 5 seeds:
#   for method in naive_ft ewc l2p_prompt dualprompt coda_prompt fusevolve_mode_a fusevolve_mode_b; do
#     for order in order1 order2 order3; do
#       for seed in 42 123 2026 777 999; do
#         python3 scripts/train_us_continual.py \
#           --method "$method" --order "$order" --seed "$seed" --epochs-per-stage 20 \
#           --run-name "us2d_${method}_${order}_seed${seed}"
#       done
#     done
#   done
#
# Continual gating ablation (w/o autonomous Rewire-to-Expand escalation):
#   python3 scripts/train_us_continual.py --method fusevolve_mode_a --order order1 --seed 42 --disable-expand-escalation

# ==============================================================================
# 4. IXI-577 (Leave-One-Hospital-Out Label-Free Profiler Audit)
# ==============================================================================
#   python3 scripts/eval_e4_ixi_loho.py --data-root data/ixi --seed 42 --run-name e4_ixi_577_loho

# ==============================================================================
# 5. External Reference Baselines (Optional Upstream Repositories)
# ==============================================================================
# Clone upstream repos into external_baselines/ first:
#   - external_baselines/huang2025_deep_evidential_fusion (iWeisskohl/Deep-evidential-fusion)
#   - external_baselines/medsegx_nbe2026                  (MedSegX official repo + weights)
# Then run:
#   python3 scripts/train_official_huang2025_ucsf.py --seed 42 --data-root data/ucsf_pdgm_full
#   python3 scripts/eval_official_medsegx_ucsf.py --seed 42 --data-root data/ucsf_pdgm_full

EOF
