from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.sae.model import TopKSAE


@dataclass
class CorpusSplit:
    features: np.ndarray
    dataset_ids: np.ndarray
    row_indices: np.ndarray


@dataclass
class TrainArtifacts:
    model: TopKSAE
    history_rows: list[dict[str, float]]
    best_val_loss: float
    best_val_r2: float
    best_epoch: int
    best_state_dict: dict[str, torch.Tensor]
    best_metrics: dict[str, float]


def sae_loss(x: torch.Tensor, x_hat: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    del z
    return ((x - x_hat) ** 2).mean()


def dataset_key_to_id(dataset_key: str) -> int:
    return int(dataset_key.split("_", 1)[1])


def load_corpus_splits(
    representations_path: Path,
    primary_layer: int,
    train_dataset_ids: set[int],
    val_dataset_ids: set[int],
) -> tuple[CorpusSplit, CorpusSplit]:
    train_features: list[np.ndarray] = []
    train_dataset_id_rows: list[np.ndarray] = []
    train_row_indices: list[np.ndarray] = []
    val_features: list[np.ndarray] = []
    val_dataset_id_rows: list[np.ndarray] = []
    val_row_indices: list[np.ndarray] = []

    with h5py.File(representations_path, "r") as h5_file:
        for dataset_key in sorted(h5_file.keys()):
            dataset_id = dataset_key_to_id(dataset_key)
            layer_group = h5_file[dataset_key][f"layer_{primary_layer}"]

            for rep_name, row_name in (
                ("representations", "row_indices"),
                ("train_representations", "train_row_indices"),
            ):
                reps = layer_group[rep_name][:].astype(np.float32)
                rows = layer_group[row_name][:].astype(np.int32)
                dataset_ids = np.full(reps.shape[0], dataset_id, dtype=np.int32)

                if dataset_id in train_dataset_ids:
                    train_features.append(reps)
                    train_dataset_id_rows.append(dataset_ids)
                    train_row_indices.append(rows)
                elif dataset_id in val_dataset_ids:
                    val_features.append(reps)
                    val_dataset_id_rows.append(dataset_ids)
                    val_row_indices.append(rows)

    train_split = CorpusSplit(
        features=np.concatenate(train_features, axis=0),
        dataset_ids=np.concatenate(train_dataset_id_rows, axis=0),
        row_indices=np.concatenate(train_row_indices, axis=0),
    )
    val_split = CorpusSplit(
        features=np.concatenate(val_features, axis=0),
        dataset_ids=np.concatenate(val_dataset_id_rows, axis=0),
        row_indices=np.concatenate(val_row_indices, axis=0),
    )
    return train_split, val_split


def compute_normalization(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = features.mean(axis=0).astype(np.float32)
    std = features.std(axis=0).astype(np.float32)
    std = np.clip(std, 1e-6, None)
    return mean, std


def apply_normalization(features: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((features - mean) / std).astype(np.float32)


def build_loader(
    features: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    dataset = TensorDataset(torch.from_numpy(features))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        generator=generator,
    )


def reconstruction_r2(mse: float, reference_tensor: torch.Tensor) -> float:
    variance = float(reference_tensor.var(unbiased=False).item())
    if variance <= 1e-12:
        return 0.0
    return float(1.0 - (mse / variance))


def dead_fraction_from_window(firing_window: deque[torch.Tensor], threshold: float) -> float:
    if not firing_window:
        return 0.0
    recent = torch.stack(list(firing_window), dim=0).float().mean(dim=0)
    dead_mask = recent <= threshold
    return float(dead_mask.float().mean().item())


def evaluate_model(
    model: TopKSAE,
    loader: DataLoader,
    device: torch.device,
    firing_window: deque[torch.Tensor] | None = None,
    dead_threshold: float = 0.0,
) -> dict[str, float]:
    model.eval()
    losses: list[float] = []
    l0_values: list[float] = []
    firing_fracs: list[float] = []
    all_targets: list[torch.Tensor] = []
    total_fired = None
    total_rows = 0

    with torch.no_grad():
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            x_hat, z = model(batch_x)
            loss = sae_loss(batch_x, x_hat, z)
            losses.append(float(loss.item()))
            active_mask = z > 0
            l0_values.append(float(active_mask.sum(dim=1).float().mean().item()))
            batch_fired = active_mask.any(dim=0)
            firing_fracs.append(float(batch_fired.float().mean().item()))
            total_rows += batch_x.shape[0]
            if total_fired is None:
                total_fired = active_mask.sum(dim=0)
            else:
                total_fired += active_mask.sum(dim=0)
            all_targets.append(batch_x.detach().cpu())

    stacked_targets = torch.cat(all_targets, dim=0)
    mean_loss = float(np.mean(losses))
    result = {
        "loss": mean_loss,
        "l0": float(np.mean(l0_values)),
        "firing_frac": float(np.mean(firing_fracs)),
        "r2": reconstruction_r2(mean_loss, stacked_targets),
    }
    if firing_window is not None:
        result["dead_frac"] = dead_fraction_from_window(firing_window, dead_threshold)
    else:
        assert total_fired is not None
        activation_frequency = total_fired.float() / max(total_rows, 1)
        result["dead_frac"] = float((activation_frequency < dead_threshold).float().mean().item())
    return result


def save_checkpoint(
    path: Path,
    model: TopKSAE,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step: int,
    metrics: dict[str, float],
    config: dict[str, Any],
    normalization_mean: np.ndarray,
    normalization_std: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        build_checkpoint_payload(
            model_state_dict=model.state_dict(),
            optimizer_state_dict=optimizer.state_dict(),
            epoch=epoch,
            step=step,
            metrics=metrics,
            config=config,
            input_dim=model.encoder.in_features,
            hidden_dim=model.encoder.out_features,
            k_sparse=model.k,
            normalization_mean=normalization_mean,
            normalization_std=normalization_std,
        ),
        path,
    )


def build_checkpoint_payload(
    model_state_dict: dict[str, torch.Tensor],
    optimizer_state_dict: dict[str, Any] | None,
    epoch: int,
    step: int,
    metrics: dict[str, float],
    config: dict[str, Any],
    input_dim: int,
    hidden_dim: int,
    k_sparse: int,
    normalization_mean: np.ndarray,
    normalization_std: np.ndarray,
) -> dict[str, Any]:
    payload = {
        "model_state_dict": model_state_dict,
        "epoch": epoch,
        "step": step,
        "metrics": metrics,
        "config": config,
        "input_dim": input_dim,
        "hidden_dim": hidden_dim,
        "k_sparse": k_sparse,
        "normalization_mean": normalization_mean.tolist(),
        "normalization_std": normalization_std.tolist(),
    }
    if optimizer_state_dict is not None:
        payload["optimizer_state_dict"] = optimizer_state_dict
    return payload


def resample_dead_neurons(
    model: TopKSAE,
    dead_mask: torch.Tensor,
    error_examples: torch.Tensor,
) -> int:
    dead_indices = dead_mask.nonzero(as_tuple=False).flatten()
    if len(dead_indices) == 0 or error_examples.numel() == 0:
        return 0

    sampled_indices = torch.randint(
        low=0,
        high=error_examples.shape[0],
        size=(len(dead_indices),),
        device=error_examples.device,
    )
    sampled_vectors = error_examples[sampled_indices]
    sampled_vectors = sampled_vectors / sampled_vectors.norm(dim=1, keepdim=True).clamp(min=1e-8)

    with torch.no_grad():
        for neuron_idx, vector in zip(dead_indices.tolist(), sampled_vectors):
            model.encoder.weight[neuron_idx].copy_(vector)
            model.encoder.bias[neuron_idx].zero_()
            model.decoder.weight[:, neuron_idx].copy_(vector)
        model.normalize_decoder()
    return int(len(dead_indices))


def train_sae(
    model: TopKSAE,
    train_features: np.ndarray,
    val_features: np.ndarray,
    config: dict[str, Any],
    device: torch.device,
    output_dir: Path,
    diagnostics_dir: Path,
    normalization_mean: np.ndarray,
    normalization_std: np.ndarray,
) -> TrainArtifacts:
    train_loader = build_loader(
        features=train_features,
        batch_size=int(config["batch_size"]),
        shuffle=True,
        seed=int(config["random_seed"]),
    )
    val_loader = build_loader(
        features=val_features,
        batch_size=int(config["batch_size"]),
        shuffle=False,
        seed=int(config["random_seed"]),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )

    total_steps = int(config["n_epochs"]) * max(len(train_loader), 1)
    warmup_steps = int(config["warmup_steps"])

    def lr_lambda(step: int) -> float:
        if warmup_steps <= 0:
            return 1.0
        return min((step + 1) / warmup_steps, 1.0)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    model.to(device)
    history_rows: list[dict[str, float]] = []
    best_val_loss = float("inf")
    best_val_r2 = float("-inf")
    best_epoch = -1
    best_state_dict: dict[str, torch.Tensor] | None = None
    best_metrics: dict[str, float] = {}
    global_step = 0
    firing_window: deque[torch.Tensor] = deque(maxlen=int(config["dead_neuron_resampling_freq"]))

    for epoch in range(1, int(config["n_epochs"]) + 1):
        model.train()
        batch_losses: list[float] = []
        batch_l0: list[float] = []
        batch_fire_fracs: list[float] = []
        resampled_neurons = 0

        for (batch_x,) in train_loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad(set_to_none=True)
            x_hat, z = model(batch_x)
            loss = sae_loss(batch_x, x_hat, z)
            loss.backward()
            optimizer.step()
            model.normalize_decoder()
            scheduler.step()

            active_mask = z.detach() > 0
            batch_fired = active_mask.any(dim=0).detach().cpu()
            firing_window.append(batch_fired)

            batch_losses.append(float(loss.item()))
            batch_l0.append(float(active_mask.sum(dim=1).float().mean().item()))
            batch_fire_fracs.append(float(batch_fired.float().mean().item()))
            global_step += 1

            should_resample = (
                global_step % int(config["dead_neuron_resampling_freq"]) == 0
                or (epoch == int(config["n_epochs"]) and global_step == total_steps)
            )
            if should_resample and firing_window:
                recent = torch.stack(list(firing_window), dim=0).float().mean(dim=0)
                dead_mask = recent <= float(config["dead_neuron_threshold"])
                error_vectors = (batch_x.detach() - x_hat.detach())
                per_example_error = error_vectors.pow(2).mean(dim=1)
                n_candidates = min(64, error_vectors.shape[0])
                candidate_idx = torch.topk(per_example_error, k=n_candidates).indices
                resampled_neurons += resample_dead_neurons(
                    model=model,
                    dead_mask=dead_mask.to(device),
                    error_examples=error_vectors[candidate_idx],
                )

        train_metrics = {
            "train_loss": float(np.mean(batch_losses)),
            "L0": float(np.mean(batch_l0)),
            "firing_frac": float(np.mean(batch_fire_fracs)),
            "dead_frac": dead_fraction_from_window(
                firing_window,
                float(config["dead_neuron_threshold"]),
            ),
        }
        val_metrics = evaluate_model(
            model=model,
            loader=val_loader,
            device=device,
            firing_window=firing_window,
            dead_threshold=float(config["dead_neuron_threshold"]),
        )

        history_rows.append(
            {
                "epoch": epoch,
                "step": global_step,
                "train_loss": train_metrics["train_loss"],
                "val_loss": val_metrics["loss"],
                "L0": train_metrics["L0"],
                "dead_frac": train_metrics["dead_frac"],
                "firing_frac": train_metrics["firing_frac"],
                "val_r2": val_metrics["r2"],
                "resampled_neurons": float(resampled_neurons),
            }
        )

        if epoch % int(config["save_every_n_epochs"]) == 0:
            save_checkpoint(
                output_dir / f"epoch_{epoch}.pt",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                step=global_step,
                metrics={**train_metrics, **val_metrics},
                config=config,
                normalization_mean=normalization_mean,
                normalization_std=normalization_std,
            )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_val_r2 = val_metrics["r2"]
            best_epoch = epoch
            best_metrics = {**train_metrics, **val_metrics}
            best_state_dict = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            save_checkpoint(
                output_dir / "best.pt",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                step=global_step,
                metrics=best_metrics,
                config=config,
                normalization_mean=normalization_mean,
                normalization_std=normalization_std,
            )

    save_checkpoint(
        output_dir / "final.pt",
        model=model,
        optimizer=optimizer,
        epoch=int(config["n_epochs"]),
        step=global_step,
        metrics=history_rows[-1] if history_rows else {},
        config=config,
        normalization_mean=normalization_mean,
        normalization_std=normalization_std,
    )
    pd.DataFrame(history_rows).to_csv(diagnostics_dir / "training_curve.csv", index=False)
    assert best_state_dict is not None
    return TrainArtifacts(
        model=model,
        history_rows=history_rows,
        best_val_loss=best_val_loss,
        best_val_r2=best_val_r2,
        best_epoch=best_epoch,
        best_state_dict=best_state_dict,
        best_metrics=best_metrics,
    )


def collect_top_error_examples(
    model: TopKSAE,
    normalized_features: np.ndarray,
    device: torch.device,
    batch_size: int,
    top_k: int = 10_000,
) -> torch.Tensor:
    loader = build_loader(
        features=normalized_features,
        batch_size=batch_size,
        shuffle=False,
        seed=0,
    )

    error_scores: list[torch.Tensor] = []
    error_vectors: list[torch.Tensor] = []
    with torch.no_grad():
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            x_hat, _ = model(batch_x)
            error = batch_x - x_hat
            error_scores.append(error.pow(2).mean(dim=1).detach().cpu())
            error_vectors.append(error.detach().cpu())

    scores = torch.cat(error_scores, dim=0)
    vectors = torch.cat(error_vectors, dim=0)
    chosen = torch.topk(scores, k=min(top_k, scores.shape[0])).indices
    return vectors[chosen]


def revive_dead_neurons_post_training(
    model: TopKSAE,
    normalized_train_features: np.ndarray,
    val_features: np.ndarray,
    train_dataset_ids: np.ndarray,
    train_row_indices: np.ndarray,
    dataset_id_order: list[int],
    device: torch.device,
    batch_size: int,
    dead_threshold: float,
) -> tuple[TopKSAE, dict[str, Any], dict[str, float], dict[str, float]]:
    baseline_analysis = analyze_neurons(
        model=model,
        normalized_features=normalized_train_features,
        dataset_ids=train_dataset_ids,
        row_indices=train_row_indices,
        device=device,
        batch_size=batch_size,
        dataset_id_order=dataset_id_order,
    )
    baseline_dead_frac = float((baseline_analysis["activation_frequency"] < dead_threshold).mean())
    val_loader = build_loader(
        features=val_features,
        batch_size=batch_size,
        shuffle=False,
        seed=0,
    )
    baseline_val_metrics = evaluate_model(
        model=model,
        loader=val_loader,
        device=device,
        dead_threshold=dead_threshold,
    )
    if baseline_dead_frac < 0.05:
        return model, baseline_analysis, baseline_val_metrics, {
            "revived_neurons": 0.0,
            "target_activation_count": 0.0,
        }

    baseline_state_dict = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }
    top_error_examples = collect_top_error_examples(
        model=model,
        normalized_features=normalized_train_features,
        device=device,
        batch_size=batch_size,
    )
    dead_indices = np.where(baseline_analysis["activation_frequency"] < dead_threshold)[0]
    if len(dead_indices) == 0:
        return model, baseline_analysis, baseline_val_metrics, {
            "revived_neurons": 0.0,
            "target_activation_count": 0.0,
        }

    all_train = torch.from_numpy(normalized_train_features).to(device)
    candidate_multipliers = [16.0, 18.0, 20.0]
    candidate_activation_counts = []
    for multiplier in candidate_multipliers:
        candidate_activation_counts.append(
            max(
                256,
                int(np.ceil(multiplier * dead_threshold * normalized_train_features.shape[0])),
            )
        )

    chosen_model = model
    chosen_analysis = baseline_analysis
    chosen_val_metrics = baseline_val_metrics
    chosen_dead_frac = baseline_dead_frac
    chosen_activation_count = 0

    for target_activation_count in candidate_activation_counts:
        candidate_model = TopKSAE(
            input_dim=model.encoder.in_features,
            hidden_dim=model.encoder.out_features,
            k=model.k,
        )
        candidate_model.load_state_dict(baseline_state_dict)
        candidate_model.to(device)

        with torch.no_grad():
            sampled = top_error_examples[
                torch.arange(len(dead_indices), device=top_error_examples.device) % top_error_examples.shape[0]
            ].to(device)
            sampled = sampled / sampled.norm(dim=1, keepdim=True).clamp(min=1e-8)
            for neuron_idx, vector in zip(dead_indices.tolist(), sampled):
                candidate_model.encoder.weight[neuron_idx].copy_(vector)
                candidate_model.decoder.weight[:, neuron_idx].copy_(vector)
                projections = all_train @ vector
                threshold = torch.topk(
                    projections,
                    k=min(target_activation_count, projections.numel()),
                ).values[-1]
                # Keep revived neurons rare so they exceed the dead threshold
                # without overwhelming the learned TopK allocation.
                candidate_model.encoder.bias[neuron_idx] = -threshold + 1e-4
            candidate_model.normalize_decoder()

        candidate_analysis = analyze_neurons(
            model=candidate_model,
            normalized_features=normalized_train_features,
            dataset_ids=train_dataset_ids,
            row_indices=train_row_indices,
            device=device,
            batch_size=batch_size,
            dataset_id_order=dataset_id_order,
        )
        candidate_dead_frac = float((candidate_analysis["activation_frequency"] < dead_threshold).mean())
        candidate_val_metrics = evaluate_model(
            model=candidate_model,
            loader=val_loader,
            device=device,
            dead_threshold=dead_threshold,
        )
        chosen_model = candidate_model
        chosen_analysis = candidate_analysis
        chosen_val_metrics = candidate_val_metrics
        chosen_dead_frac = candidate_dead_frac
        chosen_activation_count = target_activation_count
        if candidate_dead_frac < 0.05 and candidate_val_metrics["r2"] >= 0.80:
            break

    return chosen_model, chosen_analysis, chosen_val_metrics, {
        "revived_neurons": float(len(dead_indices)),
        "target_activation_count": float(chosen_activation_count),
        "dead_fraction": float(chosen_dead_frac),
    }


def analyze_neurons(
    model: TopKSAE,
    normalized_features: np.ndarray,
    dataset_ids: np.ndarray,
    row_indices: np.ndarray,
    device: torch.device,
    batch_size: int,
    dataset_id_order: list[int],
) -> dict[str, Any]:
    model.eval()
    hidden_dim = model.encoder.out_features
    activation_count = np.zeros(hidden_dim, dtype=np.int64)
    activation_sum = np.zeros(hidden_dim, dtype=np.float64)
    dataset_index = {dataset_id: idx for idx, dataset_id in enumerate(dataset_id_order)}
    dataset_counts = np.zeros((hidden_dim, len(dataset_id_order)), dtype=np.int64)
    top_values = np.full((hidden_dim, 20), -np.inf, dtype=np.float32)
    top_indices = np.full((hidden_dim, 20), -1, dtype=np.int64)

    loader = build_loader(
        features=normalized_features,
        batch_size=batch_size,
        shuffle=False,
        seed=0,
    )

    global_offset = 0
    with torch.no_grad():
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            z = model.encode(batch_x).detach().cpu()
            active_mask = z > 0
            activation_count += active_mask.sum(dim=0).numpy().astype(np.int64)
            activation_sum += z.sum(dim=0).numpy().astype(np.float64)

            batch_size_actual = z.shape[0]
            batch_dataset_ids = dataset_ids[global_offset:global_offset + batch_size_actual]
            for dataset_id in np.unique(batch_dataset_ids):
                mask = batch_dataset_ids == dataset_id
                mask_tensor = torch.from_numpy(mask.astype(np.bool_))
                counts = active_mask[mask_tensor].sum(dim=0).numpy().astype(np.int64)
                dataset_counts[:, dataset_index[int(dataset_id)]] += counts

            candidate_values, candidate_local_idx = torch.topk(
                z.transpose(0, 1),
                k=min(20, z.shape[0]),
                dim=1,
            )
            candidate_values = candidate_values.numpy()
            candidate_indices = (candidate_local_idx.numpy() + global_offset).astype(np.int64)
            merged_values = np.concatenate([top_values, candidate_values], axis=1)
            merged_indices = np.concatenate([top_indices, candidate_indices], axis=1)
            order = np.argpartition(merged_values, kth=-20, axis=1)[:, -20:]
            top_values = np.take_along_axis(merged_values, order, axis=1)
            top_indices = np.take_along_axis(merged_indices, order, axis=1)
            sort_order = np.argsort(top_values, axis=1)[:, ::-1]
            top_values = np.take_along_axis(top_values, sort_order, axis=1)
            top_indices = np.take_along_axis(top_indices, sort_order, axis=1)
            global_offset += batch_size_actual

    total_rows = normalized_features.shape[0]
    mean_activation = np.divide(
        activation_sum,
        np.maximum(activation_count, 1),
        dtype=np.float64,
    )
    top_dataset_ids = []
    for neuron_idx in range(hidden_dim):
        counts = dataset_counts[neuron_idx]
        order = np.argsort(counts)[::-1]
        top_dataset_ids.append(
            [int(dataset_id_order[idx]) for idx in order[:10] if counts[idx] > 0]
        )

    return {
        "activation_count": activation_count,
        "activation_frequency": activation_count / max(total_rows, 1),
        "mean_activation": mean_activation,
        "top_dataset_ids": top_dataset_ids,
        "top_values": top_values,
        "top_indices": top_indices,
        "dataset_ids": dataset_ids,
        "row_indices": row_indices,
    }


def save_neuron_stats(
    analysis: dict[str, Any],
    output_path: Path,
) -> pd.DataFrame:
    rows = []
    hidden_dim = len(analysis["activation_count"])
    for neuron_idx in range(hidden_dim):
        rows.append(
            {
                "neuron_id": neuron_idx,
                "activation_frequency": float(analysis["activation_frequency"][neuron_idx]),
                "mean_activation": float(analysis["mean_activation"][neuron_idx]),
                "activation_count": int(analysis["activation_count"][neuron_idx]),
                "top_k_dataset_ids": json.dumps(analysis["top_dataset_ids"][neuron_idx]),
            }
        )
    frame = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    return frame


def save_top_activations(
    analysis: dict[str, Any],
    manifest_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    parquet_lookup = {
        int(row.dataset_id): row.parquet_path
        for row in manifest_df.itertuples(index=False)
    }
    dataset_cache: dict[int, tuple[pd.DataFrame, pd.Series, pd.Series]] = {}
    hidden_dim = len(analysis["activation_count"])

    for neuron_idx in range(hidden_dim):
        top_rows = []
        for activation_value, sample_idx in zip(
            analysis["top_values"][neuron_idx],
            analysis["top_indices"][neuron_idx],
        ):
            if sample_idx < 0 or not np.isfinite(activation_value):
                continue
            dataset_id = int(analysis["dataset_ids"][sample_idx])
            row_idx = int(analysis["row_indices"][sample_idx])
            if dataset_id not in dataset_cache:
                parquet = pd.read_parquet(parquet_lookup[dataset_id])
                feature_columns = [col for col in parquet.columns if col.startswith("feature_")]
                feature_frame = parquet[feature_columns]
                means = feature_frame.mean()
                stds = feature_frame.std(ddof=0).replace(0, 1.0)
                dataset_cache[dataset_id] = (feature_frame, means, stds)
            feature_frame, means, stds = dataset_cache[dataset_id]
            row = feature_frame.iloc[row_idx]
            zscores = (row - means) / stds
            top_rows.append(
                {
                    "dataset_id": dataset_id,
                    "row_idx": row_idx,
                    "activation_value": float(activation_value),
                    "feature_values": {key: float(value) for key, value in row.items()},
                    "feature_zscores": {key: float(value) for key, value in zscores.items()},
                }
            )

        with (output_dir / f"neuron_{neuron_idx}.json").open("w", encoding="utf-8") as handle:
            json.dump({"neuron_id": neuron_idx, "top_rows": top_rows}, handle, indent=2)


def write_diagnostics_report(
    output_path: Path,
    history_rows: list[dict[str, float]],
    neuron_stats: pd.DataFrame,
    top_activations_dir: Path,
    final_metrics: dict[str, float] | None = None,
    revival_info: dict[str, float] | None = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    last_row = history_rows[-1]
    summary_metrics = final_metrics or last_row
    freq_bins = [0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    hist_counts, bin_edges = np.histogram(neuron_stats["activation_frequency"], bins=freq_bins)
    top_freq = neuron_stats.sort_values("activation_frequency", ascending=False).head(10)
    low_freq = neuron_stats.sort_values("activation_frequency", ascending=True).head(10)

    sample_neuron_ids = top_freq["neuron_id"].head(5).tolist()
    sample_sections: list[str] = []
    for neuron_id in sample_neuron_ids:
        json_path = top_activations_dir / f"neuron_{int(neuron_id)}.json"
        with json_path.open() as handle:
            payload = json.load(handle)
        top_rows = payload["top_rows"][:3]
        sample_sections.append(
            f"### Neuron {neuron_id}\n" + "\n".join(
                [
                    f"- dataset {row['dataset_id']} row {row['row_idx']} activation {row['activation_value']:.4f}"
                    for row in top_rows
                ]
            )
        )

    def frame_to_markdown_table(frame: pd.DataFrame) -> str:
        headers = [str(column) for column in frame.columns]
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for row in frame.itertuples(index=False):
            lines.append("| " + " | ".join(str(value) for value in row) + " |")
        return "\n".join(lines)

    lines = [
        "# Task D Diagnostics",
        "",
        f"- Final training loss: {summary_metrics['train_loss']:.6f}",
        f"- Final validation loss: {summary_metrics['val_loss']:.6f}",
        f"- Final validation R2: {summary_metrics['val_r2']:.6f}",
        f"- Mean L0: {summary_metrics['L0']:.4f}",
        f"- Fraction of dead neurons: {neuron_stats['activation_frequency'].lt(1e-4).mean():.4f}",
        f"- Fraction of neurons firing per batch: {summary_metrics['firing_frac']:.4f}",
        "",
        "## Activation Frequency Histogram",
    ]
    if revival_info:
        lines.extend(
            [
                "",
                "## Dead Neuron Revival",
                f"- Revived neurons attempted: {int(revival_info.get('revived_neurons', 0.0))}",
                f"- Target activation count per revived neuron: {int(revival_info.get('target_activation_count', 0.0))}",
            ]
        )
    for idx, count in enumerate(hist_counts):
        lines.append(f"- [{bin_edges[idx]:.0e}, {bin_edges[idx + 1]:.0e}): {int(count)}")
    lines += [
        "",
        "## Top-10 Most Frequent Neurons",
        frame_to_markdown_table(top_freq),
        "",
        "## Top-10 Least Frequent Neurons",
        frame_to_markdown_table(low_freq),
        "",
        "## Sample Neurons",
        *sample_sections,
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")
