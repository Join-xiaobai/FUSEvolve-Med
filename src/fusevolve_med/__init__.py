"""FUSEvolve-Med: Reliability- and Conflict-Driven Autonomous Evolution of Multimodal Fusion Topologies."""

from .evidential import (
    EvidentialHead,
    EvidentialOutput,
    compute_aurc,
    compute_ece,
    compute_macro_dice,
    conflict_aware_evidential_fuse,
    contextual_discount,
    dempster_combine_pair,
    evidential_classification_loss,
    opinion_to_probs,
)
from .evolution_gate import (
    ConstrainedStatisticalGate,
    EvolutionAction,
    GateConfig,
    GateDecision,
    GateMetrics,
    recommend_evolution_action,
)
from .model import FUSEvolveMedModel, FUSEvolveOutput
from .operators import FusionOperatorBank, FusionOperatorId, OPERATOR_NAMES
from .profiler import LabelFreeAlignmentEstimator, SourceReliabilityEstimator
from .topology_controller import FusionTopologyController, TopologyDecision

__version__ = "0.2.0"

__all__ = [
    "ConstrainedStatisticalGate",
    "EvidentialHead",
    "EvidentialOutput",
    "EvolutionAction",
    "FUSEvolveMedModel",
    "FUSEvolveOutput",
    "FusionOperatorBank",
    "FusionOperatorId",
    "FusionTopologyController",
    "GateConfig",
    "GateDecision",
    "GateMetrics",
    "LabelFreeAlignmentEstimator",
    "OPERATOR_NAMES",
    "SourceReliabilityEstimator",
    "TopologyDecision",
    "compute_aurc",
    "compute_ece",
    "compute_macro_dice",
    "conflict_aware_evidential_fuse",
    "contextual_discount",
    "dempster_combine_pair",
    "evidential_classification_loss",
    "opinion_to_probs",
    "recommend_evolution_action",
]
