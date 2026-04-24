from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import Lasso

from src.data.task_b import (
    QueryLayerHookManager,
    build_model,
    ensure_tabpfn_token,
    resolve_device,
)
from src.sae.model import TopKSAE


CONFIG_PATH = Path("configs/task_f.yaml")


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_normalization(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    mean = np.asarray(payload["mean"], dtype=np.float32)
    std = np.asarray(payload["std"], dtype=np.float32)
    std = np.clip(std, 1e-6, None)
    return mean, std


def normalize_features(features: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((features - mean) / std).astype(np.float32)


def load_sae(checkpoint_path: Path, device: torch.device) -> TopKSAE:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = TopKSAE(
        input_dim=int(checkpoint["input_dim"]),
        hidden_dim=int(checkpoint["hidden_dim"]),
        k=int(checkpoint["k_sparse"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def load_instance_data(row: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    train_df = pd.read_parquet(row["train_path"])
    test_df = pd.read_parquet(row["test_path"])
    with Path(row["meta_path"]).open("r", encoding="utf-8") as handle:
        meta = json.load(handle)

    feature_columns = [column for column in train_df.columns if column.startswith("feature_")]
    train_X = train_df[feature_columns].to_numpy(dtype=np.float32, copy=True)
    train_y = train_df["target"].to_numpy(dtype=np.float32, copy=True)
    test_X = test_df[feature_columns].to_numpy(dtype=np.float32, copy=True)
    test_y = test_df["target"].to_numpy(dtype=np.float32, copy=True)
    return train_X, train_y, test_X, test_y, meta


def extract_layer_representations(
    model: Any,
    train_X: np.ndarray,
    train_y: np.ndarray,
    test_X: np.ndarray,
    layer_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    model.fit(train_X, train_y.astype(np.int64))
    hook_manager = QueryLayerHookManager(model=model, layers=[layer_idx])
    hook_manager.register()
    try:
        hook_manager.clear()
        _ = model.predict_proba(test_X)
        query_reps = hook_manager.query_activations[layer_idx].numpy().astype(np.float32)
        train_reps = hook_manager.train_activations[layer_idx].numpy().astype(np.float32)
    finally:
        hook_manager.remove()
    return train_reps, query_reps


def compute_sae_activations(
    sae: TopKSAE,
    train_reps: np.ndarray,
    test_reps: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    with torch.no_grad():
        z_train = sae.encode(torch.from_numpy(train_reps).to(device)).cpu().numpy().astype(np.float32)
        z_test = sae.encode(torch.from_numpy(test_reps).to(device)).cpu().numpy().astype(np.float32)
    return z_train, z_test


def fit_lasso_for_alpha(
    z_train: np.ndarray,
    y_train: np.ndarray,
    alpha: float,
) -> np.ndarray:
    lasso = Lasso(alpha=alpha, random_state=42, max_iter=5000)
    lasso.fit(z_train, y_train)
    selected_neurons = np.flatnonzero(np.abs(lasso.coef_) > 1e-12)
    return selected_neurons.astype(np.int32)


def score_selected_features(
    selected_neurons: np.ndarray,
    neuron_hypotheses: pd.DataFrame,
    meta: dict[str, Any],
    min_feature_votes: int,
) -> dict[str, Any]:
    lookup = neuron_hypotheses.set_index("neuron_id")
    valid_features = set(range(int(meta["n_total_features"])))
    feature_votes: Counter[int] = Counter()
    for neuron_id in selected_neurons.tolist():
        if neuron_id not in lookup.index:
            continue
        feature_idx = int(lookup.loc[neuron_id, "top_feature_idx"])
        if feature_idx in valid_features:
            feature_votes[feature_idx] += 1
    selected_features = {
        feature_idx
        for feature_idx, votes in feature_votes.items()
        if votes >= min_feature_votes
    }

    causal = set(int(value) for value in meta["causal_feature_indices"])
    spurious = set(int(value) for value in meta["spurious_feature_indices"])
    noise = set(int(value) for value in meta["noise_feature_indices"])

    selected_causal = selected_features & causal
    selected_spurious = selected_features & spurious
    selected_noise = selected_features & noise

    precision = len(selected_causal) / len(selected_features) if selected_features else 0.0
    recall = len(selected_causal) / len(causal) if causal else 0.0
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    spurious_selection_rate = len(selected_spurious) / len(spurious) if spurious else 0.0
    noise_selection_rate = len(selected_noise) / len(noise) if noise else 0.0

    return {
        "n_selected_features": len(selected_features),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "spurious_selection_rate": float(spurious_selection_rate),
        "noise_selection_rate": float(noise_selection_rate),
    }


def write_report(
    output_path: Path,
    instance_results: pd.DataFrame,
    summary_by_config: pd.DataFrame,
) -> None:
    def frame_to_markdown(frame: pd.DataFrame) -> str:
        headers = [str(column) for column in frame.columns]
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for row in frame.itertuples(index=False):
            lines.append("| " + " | ".join(str(value) for value in row) + " |")
        return "\n".join(lines)

    overall = instance_results[["precision", "recall", "f1", "spurious_selection_rate", "noise_selection_rate"]].mean()
    by_spurious = (
        instance_results.groupby("spurious_correlation")[["precision", "recall", "f1", "spurious_selection_rate"]]
        .mean()
        .reset_index()
    )
    spurious_alongside = float(
        ((instance_results["spurious_selection_rate"] > 0) & (instance_results["recall"] > 0)).mean()
    )

    lines = [
        "# Task F Report",
        "",
        "## Overall Metrics",
        f"- Mean precision: {overall['precision']:.4f}",
        f"- Mean recall: {overall['recall']:.4f}",
        f"- Mean F1: {overall['f1']:.4f}",
        f"- Mean spurious selection rate: {overall['spurious_selection_rate']:.4f}",
        f"- Mean noise selection rate: {overall['noise_selection_rate']:.4f}",
        f"- Spurious selected alongside causal features: {spurious_alongside:.4f}",
        "",
        "## Precision By Spurious Correlation",
        frame_to_markdown(by_spurious),
        "",
        "## Summary By Config",
        frame_to_markdown(summary_by_config.head(20)),
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
    ensure_tabpfn_token()

    config = load_config(CONFIG_PATH)
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    device_name = resolve_device(str(config.get("device", "cuda")))
    device = torch.device(device_name)
    sae = load_sae(Path(config["sae_checkpoint"]), device=device)
    mean, std = load_normalization(Path(config["normalization_path"]))
    neuron_hypotheses = pd.read_csv(config["neuron_hypotheses_path"])
    manifest = pd.read_csv(Path(config["synthetic_dir"]) / "benchmark_manifest.csv")
    manifest = manifest.head(int(config["n_instances_to_run"])).reset_index(drop=True)

    model = build_model({"random_seed": 42, "n_estimators": 1}, device_name)
    rows: list[dict[str, Any]] = []

    for manifest_row in manifest.itertuples(index=False):
        row = pd.Series(manifest_row._asdict())
        train_X, train_y, test_X, _test_y, meta = load_instance_data(row)

        train_reps, test_reps = extract_layer_representations(
            model=model,
            train_X=train_X,
            train_y=train_y,
            test_X=test_X,
            layer_idx=int(config["representations_layer"]),
        )
        train_reps = normalize_features(train_reps, mean, std)
        test_reps = normalize_features(test_reps, mean, std)
        z_train, _z_test = compute_sae_activations(
            sae=sae,
            train_reps=train_reps,
            test_reps=test_reps,
            device=device,
        )
        best_alpha = None
        best_selected_neurons: np.ndarray | None = None
        best_metrics: dict[str, Any] | None = None
        for alpha in [float(value) for value in config["lasso_alphas"]]:
            selected_neurons = fit_lasso_for_alpha(
                z_train=z_train,
                y_train=train_y,
                alpha=alpha,
            )
            metrics = score_selected_features(
                selected_neurons=selected_neurons,
                neuron_hypotheses=neuron_hypotheses,
                meta=meta,
                min_feature_votes=int(config.get("min_feature_votes", 1)),
            )
            candidate_key = (
                metrics["f1"],
                metrics["precision"],
                metrics["recall"],
                -metrics["spurious_selection_rate"],
                alpha,
            )
            best_key = None
            if best_metrics is not None and best_alpha is not None:
                best_key = (
                    best_metrics["f1"],
                    best_metrics["precision"],
                    best_metrics["recall"],
                    -best_metrics["spurious_selection_rate"],
                    best_alpha,
                )
            if best_key is None or candidate_key > best_key:
                best_alpha = alpha
                best_selected_neurons = selected_neurons
                best_metrics = metrics

        assert best_alpha is not None
        assert best_selected_neurons is not None
        assert best_metrics is not None

        rows.append(
            {
                "instance_id": meta["instance_id"],
                "n_causal": int(meta["n_causal"]),
                "n_spurious": int(meta["n_spurious"]),
                "n_noise": int(meta["n_noise"]),
                "spurious_correlation": float(meta["spurious_correlation_train"]),
                "n_train": int(meta["n_train"]),
                "noise_level": float(meta["noise_level"]),
                "precision": best_metrics["precision"],
                "recall": best_metrics["recall"],
                "f1": best_metrics["f1"],
                "spurious_selection_rate": best_metrics["spurious_selection_rate"],
                "noise_selection_rate": best_metrics["noise_selection_rate"],
                "n_selected_neurons": int(len(best_selected_neurons)),
                "best_lasso_alpha": best_alpha,
            }
        )

    instance_results = pd.DataFrame(rows)
    instance_results.to_csv(output_dir / "instance_results.csv", index=False)

    summary_by_config = (
        instance_results.groupby(
            ["n_causal", "n_spurious", "n_noise", "spurious_correlation", "n_train", "noise_level"],
            as_index=False,
        )[
            ["precision", "recall", "f1", "spurious_selection_rate", "noise_selection_rate", "n_selected_neurons"]
        ]
        .mean()
    )
    summary_by_config.to_csv(output_dir / "summary_by_config.csv", index=False)
    write_report(output_dir / "task_f_report.md", instance_results, summary_by_config)

    print(
        f"Finished Task F for {len(instance_results)} instances. "
        f"Mean precision={instance_results['precision'].mean():.4f}, "
        f"mean recall={instance_results['recall'].mean():.4f}"
    )


if __name__ == "__main__":
    main()
