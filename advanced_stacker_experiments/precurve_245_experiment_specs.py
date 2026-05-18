from __future__ import annotations


RIDGE_ALPHAS = [0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
ELASTICNET_ALPHAS = [0.001, 0.003, 0.01, 0.03]
ELASTICNET_L1 = [0.02, 0.05, 0.10]


def _base_specs() -> dict[str, dict]:
    return {
        "PC00_legacy_feature_audit": {
            "type": "audit",
            "feature_groups": ["legacy_e2"],
            "description": "Audit legacy E2 feature frame and timestamp gaps.",
        },
        "PC01_legacy_rebuild_control": {
            "type": "stacker",
            "model": "ridge",
            "feature_groups": ["legacy_e2"],
            "peak_other_lambda": 0.30,
            "description": "Legacy 245-feature E2 Ridge rebuild control.",
        },
        "PC10a_e2p_scalar_ridge_stack_only": {
            "type": "stacker",
            "model": "ridge",
            "feature_groups": ["legacy_e2", "pc_scalar"],
            "peak_other_lambda": 0.30,
            "description": "Legacy E2 plus scalar precurve features, stacker only.",
        },
        "PC10b_e2wp_scalar_ridge_full_residual": {
            "type": "stacker",
            "model": "ridge",
            "feature_groups": ["legacy_e2", "pc_scalar"],
            "peak_other_lambda": 0.30,
            "raw_residual": True,
            "description": "Legacy E2 plus scalar precurve features, then low-cap raw residual.",
        },
        "PC11_e2p_scalar_elasticnet": {
            "type": "stacker",
            "model": "elasticnet",
            "feature_groups": ["legacy_e2", "pc_scalar"],
            "peak_other_lambda": 0.30,
            "description": "ElasticNet over legacy E2 plus scalar precurve features.",
        },
        "PC20_e2p_precurve_phase_minimal": {
            "type": "stacker",
            "model": "ridge",
            "feature_groups": ["legacy_e2", "pc_scalar", "pc_phase_minimal"],
            "peak_other_lambda": 0.30,
            "description": "Precurve phase for four source precurve series.",
        },
        "PC21_e2p_precurve_phase_mirror_original": {
            "type": "stacker",
            "model": "ridge",
            "feature_groups": ["legacy_e2", "pc_scalar", "pc_phase_mirror"],
            "peak_other_lambda": 0.30,
            "description": "Precurve phase mirror of original E2 seven-series phase block.",
        },
        "PC22_e2p_precurve_delta_phase": {
            "type": "stacker",
            "model": "ridge",
            "feature_groups": ["legacy_e2", "pc_scalar", "pc_phase_delta"],
            "peak_other_lambda": 0.30,
            "description": "Phase features over precurve minus original deltas.",
        },
        "PC23A_e2p_dual_phase_pruned_scalar": {
            "type": "stacker",
            "model": "ridge",
            "feature_groups": ["legacy_e2", "pc_scalar"],
            "peak_other_lambda": 0.30,
            "description": "PC23 ablation A: scalar only.",
        },
        "PC23B_e2p_dual_phase_pruned_minimal": {
            "type": "stacker",
            "model": "ridge",
            "feature_groups": ["legacy_e2", "pc_scalar", "pc_phase_minimal"],
            "peak_other_lambda": 0.30,
            "description": "PC23 ablation B: scalar plus minimal phase.",
        },
        "PC23C_e2p_dual_phase_pruned_mirror": {
            "type": "stacker",
            "model": "ridge",
            "feature_groups": ["legacy_e2", "pc_scalar", "pc_phase_mirror"],
            "peak_other_lambda": 0.30,
            "description": "PC23 ablation C: scalar plus mirror phase.",
        },
        "PC23D_e2p_dual_phase_pruned_delta": {
            "type": "stacker",
            "model": "ridge",
            "feature_groups": ["legacy_e2", "pc_scalar", "pc_phase_delta"],
            "peak_other_lambda": 0.30,
            "description": "PC23 ablation D: scalar plus delta phase.",
        },
        "PC30a_windspace_scalar_only": {
            "type": "stacker",
            "model": "ridge",
            "feature_groups": ["legacy_e2", "pc_scalar", "pc_windspace"],
            "peak_other_lambda": 0.30,
            "description": "Wind-space candidate as scalar feature.",
        },
        "PC30b_windspace_with_phase_32": {
            "type": "stacker",
            "model": "ridge",
            "feature_groups": ["legacy_e2", "pc_scalar", "pc_windspace", "pc_phase_windspace"],
            "peak_other_lambda": 0.30,
            "description": "Wind-space candidate with its own 32-feature phase block.",
        },
        "PC30c_windspace_constrained_blend": {
            "type": "candidate_blend",
            "candidate": "pc__pred_windspace",
            "alpha": 0.10,
            "cap": 10.0,
            "gate": "pc__gate_ramp_5_12",
            "description": "Small constrained blend from champion toward wind-space candidate.",
        },
        "PC31_regime_windspace_weights": {
            "type": "candidate_blend",
            "candidate": "pc__pred_windspace_regime",
            "alpha": 0.10,
            "cap": 10.0,
            "gate": "pc__gate_ramp_5_12",
            "description": "Regime-weighted wind-space candidate as constrained blend.",
        },
        "PC40_e2w_raw_residual_precurve_low_capacity": {
            "type": "raw_residual_only",
            "feature_groups": ["pc_scalar"],
            "description": "Low-cap raw-weather residual on top of fixed champion with selected precurve features.",
        },
        "PC41_linear_residual_precurve": {
            "type": "linear_residual_only",
            "feature_groups": ["pc_scalar"],
            "description": "Linear residual correction over selected raw aggregates and precurve scalar features.",
        },
        "PC50_distilled_alpha_gate_245": {
            "type": "alpha_gate",
            "candidate": "pred_wd40_mw",
            "cap": 10.0,
            "alpha_max": 0.25,
            "gate": "pc__gate_ramp_5_12",
            "description": "Learn alpha for champion-to-precurve candidate delta.",
        },
        "PC51_regime_alpha_table": {
            "type": "regime_alpha_table",
            "candidate": "pred_wd40_mw",
            "cap": 10.0,
            "description": "Interpretable alpha table by wind/disagreement/month/hour regimes.",
        },
        "PC70_dip_veto_for_precurve_positive_correction": {
            "type": "candidate_blend",
            "candidate": "pred_wd40_mw",
            "alpha": 0.15,
            "cap": 10.0,
            "gate": "pc__gate_ramp_5_12",
            "dip_veto": True,
            "description": "Positive precurve correction with high-wind dip veto.",
        },
        "PC71_peak_rescue_precurve_source_agreement": {
            "type": "peak_rescue",
            "alpha": 0.10,
            "cap": 12.0,
            "description": "Small positive rescue if a source/precurve candidate sees a hidden peak.",
        },
    }


def experiment_specs(selected) -> list[dict]:
    specs = _base_specs()
    aliases = {
        "all": list(specs),
        "batch_a": [
            "PC00_legacy_feature_audit",
            "PC01_legacy_rebuild_control",
            "PC10a_e2p_scalar_ridge_stack_only",
            "PC10b_e2wp_scalar_ridge_full_residual",
            "PC11_e2p_scalar_elasticnet",
            "PC12_e2p_scalar_constrained_delta",
        ],
        "batch_b": [
            "PC20_e2p_precurve_phase_minimal",
            "PC21_e2p_precurve_phase_mirror_original",
            "PC22_e2p_precurve_delta_phase",
            "PC23A_e2p_dual_phase_pruned_scalar",
            "PC23B_e2p_dual_phase_pruned_minimal",
            "PC23C_e2p_dual_phase_pruned_mirror",
            "PC23D_e2p_dual_phase_pruned_delta",
        ],
        "batch_c": [
            "PC30a_windspace_scalar_only",
            "PC30b_windspace_with_phase_32",
            "PC30c_windspace_constrained_blend",
            "PC31_regime_windspace_weights",
            "PC50_distilled_alpha_gate_245",
            "PC51_regime_alpha_table",
        ],
        "batch_d": [
            "PC40_e2w_raw_residual_precurve_low_capacity",
            "PC41_linear_residual_precurve",
            "PC70_dip_veto_for_precurve_positive_correction",
            "PC71_peak_rescue_precurve_source_agreement",
        ],
    }

    names: list[str] = []
    for item in selected or ["batch_a"]:
        key = item.lower()
        if key in aliases:
            names.extend(aliases[key])
        else:
            names.append(item)

    expanded: list[dict] = []
    for name in names:
        if name == "PC12_e2p_scalar_constrained_delta":
            for gate in ["pc__gate_ramp_5_12", "pc__gate_ramp_7_10", "pc__gate_adaptive_g0_like"]:
                for alpha in [0.05, 0.10, 0.15, 0.20]:
                    for cap in [4.0, 6.0, 8.0, 10.0]:
                        exp_id = f"PC12_{gate.replace('pc__gate_', '')}_a{int(alpha * 100):03d}_cap{int(cap):02d}"
                        expanded.append(
                            {
                                "name": exp_id,
                                "type": "constrained_delta",
                                "model": "ridge",
                                "feature_groups": ["pc_scalar"],
                                "alpha": alpha,
                                "cap": cap,
                                "gate": gate,
                                "description": "Constrained learned residual correction over champion.",
                            }
                        )
            continue
        if name not in specs:
            raise KeyError(f"Unknown precurve 245 experiment: {name}")
        spec = specs[name].copy()
        spec["name"] = name
        expanded.append(spec)
    return expanded
