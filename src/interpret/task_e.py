from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.interpret.hypothesis import NeuronInterpretation, build_interpretation
from src.interpret.report import render_html_report


CONFIG_PATH = Path("configs/task_e.yaml")


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


class DatasetCache:
    def __init__(self, manifest_df: pd.DataFrame) -> None:
        self.parquet_lookup = {
            int(row.dataset_id): Path(row.parquet_path)
            for row in manifest_df.itertuples(index=False)
        }
        self.cache: dict[int, tuple[pd.DataFrame, pd.DataFrame]] = {}

    def get(self, dataset_id: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        if dataset_id not in self.cache:
            frame = pd.read_parquet(self.parquet_lookup[dataset_id])
            feature_columns = [column for column in frame.columns if column.startswith("feature_")]
            feature_frame = frame[feature_columns].copy()
            means = feature_frame.mean()
            stds = feature_frame.std(ddof=0).replace(0, 1.0)
            zscores = (feature_frame - means) / stds
            self.cache[dataset_id] = (feature_frame, zscores)
        return self.cache[dataset_id]


def feature_name_to_idx(feature_name: str) -> int:
    return int(feature_name.split("_", 1)[1])


def load_top_rows(path: Path, n_top_rows: int) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["top_rows"][:n_top_rows]


def sample_random_contrast_rows(
    top_rows: list[dict[str, Any]],
    cache: DatasetCache,
    n_random_rows: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    used_rows_by_dataset: dict[int, set[int]] = defaultdict(set)
    dataset_order: list[int] = []
    for row in top_rows:
        dataset_id = int(row["dataset_id"])
        used_rows_by_dataset[dataset_id].add(int(row["row_idx"]))
        if dataset_id not in dataset_order:
            dataset_order.append(dataset_id)

    candidates: list[tuple[int, int]] = []
    for dataset_id in dataset_order:
        _, zscores = cache.get(dataset_id)
        for row_idx in range(len(zscores)):
            if row_idx not in used_rows_by_dataset[dataset_id]:
                candidates.append((dataset_id, row_idx))

    if not candidates:
        return []

    sampled = rng.sample(candidates, k=min(n_random_rows, len(candidates)))
    contrast_rows = []
    for dataset_id, row_idx in sampled:
        _, zscores = cache.get(dataset_id)
        zscore_row = zscores.iloc[row_idx]
        contrast_rows.append(
            {
                "dataset_id": dataset_id,
                "row_idx": row_idx,
                "feature_zscores": {
                    key: float(value)
                    for key, value in zscore_row.items()
                    if pd.notna(value)
                },
            }
        )
    return contrast_rows


def compute_feature_stats(
    top_rows: list[dict[str, Any]],
    random_rows: list[dict[str, Any]],
) -> dict[int, dict[str, float]]:
    top_values: dict[int, list[float]] = defaultdict(list)
    random_abs_values: dict[int, list[float]] = defaultdict(list)

    for row in top_rows:
        for feature_name, zscore in row["feature_zscores"].items():
            top_values[feature_name_to_idx(feature_name)].append(float(zscore))

    for row in random_rows:
        for feature_name, zscore in row["feature_zscores"].items():
            random_abs_values[feature_name_to_idx(feature_name)].append(abs(float(zscore)))

    feature_stats: dict[int, dict[str, float]] = {}
    for feature_idx, signed_values in top_values.items():
        values = np.asarray(signed_values, dtype=np.float32)
        random_values = np.asarray(random_abs_values.get(feature_idx, []), dtype=np.float32)
        mean_abs = float(np.mean(np.abs(values)))
        mean_signed = float(np.mean(values))
        std = float(np.std(values))
        contrast = mean_abs - float(np.mean(random_values)) if random_values.size else mean_abs
        sign_consistency = float(np.mean(values > 0))
        feature_stats[feature_idx] = {
            "mean_abs_zscore": mean_abs,
            "mean_zscore": mean_signed,
            "std_zscore": std,
            "contrast_zscore": contrast,
            "sign_consistency": sign_consistency,
        }
    return feature_stats


def interpretation_to_row(interpretation: NeuronInterpretation) -> dict[str, Any]:
    return {
        "neuron_id": interpretation.neuron_id,
        "hypothesis_string": interpretation.hypothesis_string,
        "quality": interpretation.quality,
        "monosemanticity_score": interpretation.monosemanticity_score,
        "top_feature_idx": interpretation.top_feature_idx,
        "top_feature_direction": interpretation.top_feature_direction,
        "top_feature_mean_abs_z": interpretation.top_feature_mean_abs_z,
        "top_feature_contrast_z": interpretation.top_feature_contrast_z,
        "top_feature_sign_consistency": interpretation.top_feature_sign_consistency,
        "second_feature_idx": interpretation.second_feature_idx,
        "second_feature_direction": interpretation.second_feature_direction,
        "activation_frequency": interpretation.activation_frequency,
        "mean_activation_when_active": interpretation.mean_activation_when_active,
    }


def stratified_sample_neurons(hypotheses_df: pd.DataFrame, seed: int) -> list[int]:
    rng = random.Random(seed)
    targets = [("clean", 20), ("diffuse", 20), ("dead", 10)]
    sampled: list[int] = []
    seen: set[int] = set()

    for quality, count in targets:
        candidates = hypotheses_df.loc[hypotheses_df["quality"] == quality, "neuron_id"].tolist()
        rng.shuffle(candidates)
        for neuron_id in candidates[:count]:
            sampled.append(int(neuron_id))
            seen.add(int(neuron_id))

    if len(sampled) < 50:
        remaining = [int(neuron_id) for neuron_id in hypotheses_df["neuron_id"].tolist() if int(neuron_id) not in seen]
        rng.shuffle(remaining)
        sampled.extend(remaining[: 50 - len(sampled)])
    return sampled[:50]


def main() -> None:
    config = load_config(CONFIG_PATH)
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_df = pd.read_csv(config["manifest_path"])
    stats_df = pd.read_csv(Path(config["top_activations_dir"]).parent / "neuron_stats.csv")
    stats_by_neuron = stats_df.set_index("neuron_id")
    cache = DatasetCache(manifest_df)
    rng = random.Random(int(config["random_seed"]))

    interpretation_rows: list[dict[str, Any]] = []
    report_payloads: dict[int, dict[str, Any]] = {}

    neuron_json_paths = sorted(Path(config["top_activations_dir"]).glob("neuron_*.json"))
    for json_path in neuron_json_paths:
        neuron_id = int(json_path.stem.split("_", 1)[1])
        top_rows = load_top_rows(json_path, int(config["n_top_rows"]))
        random_rows = sample_random_contrast_rows(
            top_rows=top_rows,
            cache=cache,
            n_random_rows=int(config["n_random_rows"]),
            rng=rng,
        )
        feature_stats = compute_feature_stats(top_rows=top_rows, random_rows=random_rows)
        interpretation = build_interpretation(
            neuron_id=neuron_id,
            activation_frequency=float(stats_by_neuron.loc[neuron_id, "activation_frequency"]),
            mean_activation_when_active=float(stats_by_neuron.loc[neuron_id, "mean_activation"]),
            feature_stats=feature_stats,
            dead_neuron_max_freq=float(config["dead_neuron_max_freq"]),
            min_zscore_clean=float(config["min_zscore_clean"]),
            top_feature_dominance_threshold=float(config["top_feature_dominance_threshold"]),
        )
        interpretation_rows.append(interpretation_to_row(interpretation))
        report_payloads[neuron_id] = {
            "interpretation": interpretation_to_row(interpretation),
            "top_rows": top_rows,
            "feature_rows": [
                {
                    "feature_idx": signal.feature_idx,
                    "mean_abs_zscore": signal.mean_abs_zscore,
                    "mean_zscore": signal.mean_zscore,
                    "contrast_zscore": signal.contrast_zscore,
                }
                for signal in interpretation.feature_signals
            ],
        }

    hypotheses_df = pd.DataFrame(interpretation_rows).sort_values("neuron_id").reset_index(drop=True)
    hypotheses_path = output_dir / "neuron_hypotheses.csv"
    hypotheses_df.to_csv(hypotheses_path, index=False)

    quality_counts = dict(Counter(hypotheses_df["quality"]))
    with (output_dir / "quality_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(quality_counts, handle, indent=2)

    sampled_neuron_ids = stratified_sample_neurons(hypotheses_df, seed=int(config["random_seed"]))
    sampled_neurons = [report_payloads[neuron_id] for neuron_id in sampled_neuron_ids]
    render_html_report(
        output_path=output_dir / "gate1_neuron_review.html",
        hypotheses_df=hypotheses_df,
        sampled_neurons=sampled_neurons,
        quality_counts=quality_counts,
    )

    print(f"Wrote {len(hypotheses_df)} neuron hypotheses and {len(sampled_neurons)} review cards")


if __name__ == "__main__":
    main()
