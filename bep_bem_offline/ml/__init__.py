"""
Machine Learning emulation pipeline for WRF BEP-BEM urban canopy physics.
"""

from .schema import (
    NZ_CANOPY,
    DZ_U,
    DT_URB_DEFAULT,
    D_STATIC,
    D_DYN,
    D_OUT,
    D_STATE,
    STATIC_FEATURE_NAMES,
    DYN_FEATURE_NAMES,
    TARGET_NAMES,
    STATE_NAMES,
    FeatureScaler,
    extract_static_features,
    pack_dynamic_features,
    pack_targets,
    unpack_targets,
    compute_canopy_masks_np,
)
from .data_gen import (
    REGIME_SPECS,
    compute_solar_geometry,
    generate_synoptic_forcing,
    sample_urban_configs,
    build_params_from_config,
    generate_dataset,
    load_dataset,
    split_dataset,
    load_forcing_from_dataframe,
)
from .models import (
    PhysicsOutputHead,
    HybridPhysicsGRU,
    ReducedStateMLP,
    PhysicsHybridModel,
    ConservingPhysicsHybridModel,
    HybridBEPBEMEmulator,
    ReducedStateBEPBEMEmulator,
    PhysicsHybridBEPBEMEmulator,
    ConservingPhysicsHybridBEPBEMEmulator,
    InstantaneousBEPBEMEmulator,
    compute_analytical_drag_and_geom,
)
from .baselines import (
    ClimatologyBaseline,
    InstantaneousMLP,
    LaggedTabularBaseline,
    build_lagged_features,
)
from .train import (
    composite_physics_loss,
    train_instantaneous_mlp,
    train_hybrid_gru,
    train_reduced_state_mlp,
    train_physics_hybrid,
    train_conserving_physics_hybrid,
)
from .evaluate import (
    predict_neural_split,
    evaluate_open_loop_metrics,
    evaluate_slices,
    run_coupled_pbl_benchmark,
    benchmark_cpu_latency,
    generate_evaluation_plots,
)
from .fortran_export import (
    export_to_fortran_binary,
    generate_fortran_module,
    verify_binary_export_parity,
    write_parity_fixture,
    try_compile_and_run_fortran_parity,
)
from .catalog import (
    SCHEMA_VERSION,
    ARCHITECTURE_REGISTRY,
    CATALOG_CSV_COLUMNS,
    infer_arch_version,
    count_parameters,
    compute_file_sha256,
    get_git_provenance,
    get_environment_provenance,
    save_model_checkpoint,
    load_model_checkpoint,
    RunContext,
    ExperimentCatalog,
)
from .conservation import audit_conservation_metrics
from .faithfulness import run_faithfulness_audit

__all__ = [
    "NZ_CANOPY", "DZ_U", "DT_URB_DEFAULT", "D_STATIC", "D_DYN", "D_OUT", "D_STATE",
    "STATIC_FEATURE_NAMES", "DYN_FEATURE_NAMES", "TARGET_NAMES", "STATE_NAMES",
    "FeatureScaler", "extract_static_features", "pack_dynamic_features",
    "pack_targets", "unpack_targets", "compute_canopy_masks_np",
    "REGIME_SPECS", "compute_solar_geometry", "generate_synoptic_forcing",
    "sample_urban_configs", "build_params_from_config", "generate_dataset",
    "load_dataset", "split_dataset", "load_forcing_from_dataframe",
    "PhysicsOutputHead", "HybridPhysicsGRU", "ReducedStateMLP",
    "PhysicsHybridModel", "ConservingPhysicsHybridModel",
    "HybridBEPBEMEmulator", "ReducedStateBEPBEMEmulator",
    "PhysicsHybridBEPBEMEmulator", "ConservingPhysicsHybridBEPBEMEmulator",
    "InstantaneousBEPBEMEmulator", "compute_analytical_drag_and_geom",
    "ClimatologyBaseline", "InstantaneousMLP", "LaggedTabularBaseline", "build_lagged_features",
    "composite_physics_loss", "train_instantaneous_mlp", "train_hybrid_gru",
    "train_reduced_state_mlp", "train_physics_hybrid", "train_conserving_physics_hybrid",
    "predict_neural_split", "evaluate_open_loop_metrics", "evaluate_slices",
    "run_coupled_pbl_benchmark", "benchmark_cpu_latency", "generate_evaluation_plots",
    "export_to_fortran_binary", "generate_fortran_module", "verify_binary_export_parity",
    "write_parity_fixture", "try_compile_and_run_fortran_parity",
    "SCHEMA_VERSION", "ARCHITECTURE_REGISTRY", "CATALOG_CSV_COLUMNS", "infer_arch_version",
    "count_parameters", "compute_file_sha256",
    "get_git_provenance", "get_environment_provenance", "save_model_checkpoint",
    "load_model_checkpoint", "RunContext", "ExperimentCatalog",
    "audit_conservation_metrics", "run_faithfulness_audit",
]
