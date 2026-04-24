from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class FeatureSignal:
    feature_idx: int
    mean_abs_zscore: float
    mean_zscore: float
    std_zscore: float
    contrast_zscore: float
    sign_consistency: float


@dataclass
class NeuronInterpretation:
    neuron_id: int
    hypothesis_string: str
    quality: str
    monosemanticity_score: float
    top_feature_idx: int
    top_feature_direction: str
    top_feature_mean_abs_z: float
    top_feature_contrast_z: float
    top_feature_sign_consistency: float
    second_feature_idx: int
    second_feature_direction: str
    activation_frequency: float
    mean_activation_when_active: float
    top_feature_share: float
    feature_signals: list[FeatureSignal]


def determine_direction(mean_zscore: float) -> str:
    if mean_zscore > 0.5:
        return "above_mean"
    if mean_zscore < -0.5:
        return "below_mean"
    return "mixed"


def generate_hypothesis(
    top_feature: int,
    direction: str,
    mean_abs_z: float,
    second_feature: int | None = None,
    second_direction: str | None = None,
    interaction_score: float | None = None,
) -> str:
    feat_name = f"feature_{top_feature}"
    if direction == "above_mean":
        hypothesis = f"{feat_name} is {mean_abs_z:.1f}σ above its column mean"
    elif direction == "below_mean":
        hypothesis = f"{feat_name} is {mean_abs_z:.1f}σ below its column mean"
    else:
        hypothesis = f"{feat_name} deviates {mean_abs_z:.1f}σ from its column mean (direction mixed)"

    if second_feature is not None and interaction_score is not None and interaction_score > 0.3:
        second_name = f"feature_{second_feature}"
        if second_direction == "above_mean":
            hypothesis += f", and {second_name} is also elevated"
        elif second_direction == "below_mean":
            hypothesis += f", while {second_name} is unusually low"
        else:
            hypothesis += f", with additional variation in {second_name}"
    return hypothesis


def build_interpretation(
    neuron_id: int,
    activation_frequency: float,
    mean_activation_when_active: float,
    feature_stats: dict[int, dict[str, float]],
    dead_neuron_max_freq: float,
    min_zscore_clean: float,
    top_feature_dominance_threshold: float,
) -> NeuronInterpretation:
    signals = [
        FeatureSignal(
            feature_idx=feature_idx,
            mean_abs_zscore=float(stats["mean_abs_zscore"]),
            mean_zscore=float(stats["mean_zscore"]),
            std_zscore=float(stats["std_zscore"]),
            contrast_zscore=float(stats["contrast_zscore"]),
            sign_consistency=float(stats["sign_consistency"]),
        )
        for feature_idx, stats in sorted(
            feature_stats.items(),
            key=lambda item: item[1]["contrast_zscore"],
            reverse=True,
        )
    ]

    if not signals:
        return NeuronInterpretation(
            neuron_id=neuron_id,
            hypothesis_string="Multiple features deviate from their means simultaneously (diffuse pattern)",
            quality="diffuse",
            monosemanticity_score=0.0,
            top_feature_idx=-1,
            top_feature_direction="mixed",
            top_feature_mean_abs_z=0.0,
            top_feature_contrast_z=0.0,
            top_feature_sign_consistency=0.0,
            second_feature_idx=-1,
            second_feature_direction="mixed",
            activation_frequency=activation_frequency,
            mean_activation_when_active=mean_activation_when_active,
            top_feature_share=0.0,
            feature_signals=[],
        )

    top_signal = signals[0]
    second_signal = signals[1] if len(signals) > 1 else None
    positive_total_signal = float(sum(max(signal.contrast_zscore, 0.0) for signal in signals))
    top_feature_share = max(top_signal.contrast_zscore, 0.0) / max(positive_total_signal, 1e-8)
    top_direction = determine_direction(top_signal.mean_zscore)
    second_direction = determine_direction(second_signal.mean_zscore) if second_signal is not None else "mixed"

    if activation_frequency < dead_neuron_max_freq:
        quality = "dead"
        hypothesis = "Neuron did not activate on any training examples"
    elif top_signal.mean_abs_zscore < min_zscore_clean:
        quality = "diffuse"
        hypothesis = "Multiple features deviate from their means simultaneously (diffuse pattern)"
    elif top_feature_share < top_feature_dominance_threshold:
        quality = "diffuse"
        hypothesis = "Multiple features deviate from their means simultaneously (diffuse pattern)"
    else:
        quality = "clean"
        hypothesis = generate_hypothesis(
            top_feature=top_signal.feature_idx,
            direction=top_direction,
            mean_abs_z=top_signal.mean_abs_zscore,
            second_feature=second_signal.feature_idx if second_signal is not None else None,
            second_direction=second_direction if second_signal is not None else None,
            interaction_score=(second_signal.contrast_zscore / max(positive_total_signal, 1e-8)) if second_signal is not None else None,
        )

    return NeuronInterpretation(
        neuron_id=neuron_id,
        hypothesis_string=hypothesis,
        quality=quality,
        monosemanticity_score=float(np.clip(top_feature_share, 0.0, 1.0)),
        top_feature_idx=top_signal.feature_idx,
        top_feature_direction=top_direction,
        top_feature_mean_abs_z=top_signal.mean_abs_zscore,
        top_feature_contrast_z=top_signal.contrast_zscore,
        top_feature_sign_consistency=top_signal.sign_consistency,
        second_feature_idx=second_signal.feature_idx if second_signal is not None else -1,
        second_feature_direction=second_direction,
        activation_frequency=activation_frequency,
        mean_activation_when_active=mean_activation_when_active,
        top_feature_share=float(np.clip(top_feature_share, 0.0, 1.0)),
        feature_signals=signals,
    )
