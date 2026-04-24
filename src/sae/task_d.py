from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
import shutil
import tempfile
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
import yaml

from src.sae.model import TopKSAE
from src.sae.train import (
    analyze_neurons,
    apply_normalization,
    build_checkpoint_payload,
    build_loader,
    evaluate_model,
    load_corpus_splits,
    revive_dead_neurons_post_training,
    save_neuron_stats,
    save_top_activations,
    train_sae,
    write_diagnostics_report,
    compute_normalization,
)


CONFIG_PATH = Path("configs/task_d.yaml")


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_available_dataset_ids(representations_path: Path) -> list[int]:
    with h5py.File(representations_path, "r") as h5_file:
        return sorted(int(key.split("_", 1)[1]) for key in h5_file.keys())


def split_dataset_ids(dataset_ids: list[int], train_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    rng = np.random.default_rng(seed)
    shuffled = list(dataset_ids)
    rng.shuffle(shuffled)
    n_train = max(1, int(round(len(shuffled) * train_fraction)))
    n_train = min(n_train, len(shuffled) - 1) if len(shuffled) > 1 else len(shuffled)
    train_ids = sorted(shuffled[:n_train])
    val_ids = sorted(shuffled[n_train:])
    return train_ids, val_ids


def save_normalization_json(path: Path, mean: np.ndarray, std: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "mean": [float(v) for v in mean],
                "std": [float(v) for v in std],
            },
            handle,
            indent=2,
        )


def save_config_copy(path: Path, config: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)


def copy_attempt_artifacts(attempt_output_dir: Path, attempt_diagnostics_dir: Path, output_dir: Path, diagnostics_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    for checkpoint_path in output_dir.glob("epoch_*.pt"):
        checkpoint_path.unlink()
    for checkpoint_path in attempt_output_dir.glob("epoch_*.pt"):
        shutil.copy2(checkpoint_path, output_dir / checkpoint_path.name)
    shutil.copy2(attempt_diagnostics_dir / "training_curve.csv", diagnostics_dir / "training_curve.csv")


def main() -> None:
    config = load_config(CONFIG_PATH)
    output_dir = Path(config["output_dir"])
    diagnostics_dir = Path(config["diagnostics_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    save_config_copy(output_dir / "config.yaml", config)

    device = resolve_device(str(config.get("device", "cuda")))
    dataset_ids = get_available_dataset_ids(Path(config["representations_path"]))
    train_dataset_ids, val_dataset_ids = split_dataset_ids(
        dataset_ids=dataset_ids,
        train_fraction=float(config["train_dataset_fraction"]),
        seed=int(config["random_seed"]),
    )

    train_split, val_split = load_corpus_splits(
        representations_path=Path(config["representations_path"]),
        primary_layer=int(config["primary_layer"]),
        train_dataset_ids=set(train_dataset_ids),
        val_dataset_ids=set(val_dataset_ids),
    )

    normalization_mean, normalization_std = compute_normalization(train_split.features)
    save_normalization_json(output_dir / "corpus_normalization.json", normalization_mean, normalization_std)

    train_features = apply_normalization(train_split.features, normalization_mean, normalization_std)
    val_features = apply_normalization(val_split.features, normalization_mean, normalization_std)

    base_config = deepcopy(config)
    base_config["device"] = str(device)

    attempts: list[dict[str, Any]] = [
        base_config,
        {**deepcopy(base_config), "k_sparse": max(10, int(base_config["k_sparse"]) // 2)},
        {**deepcopy(base_config), "expansion_factor": int(base_config["expansion_factor"]) * 2},
    ]

    best_model: TopKSAE | None = None
    best_result: dict[str, Any] | None = None
    best_state_dict: dict[str, torch.Tensor] | None = None
    best_attempt_output_dir: Path | None = None
    best_attempt_diagnostics_dir: Path | None = None
    temp_dirs: list[Path] = []
    attempted_configs: list[dict[str, Any]] = []

    try:
        for attempt_idx, attempt_config in enumerate(attempts):
            attempt_root = Path(tempfile.mkdtemp(prefix=f"task_d_attempt_{attempt_idx}_"))
            temp_dirs.append(attempt_root)
            attempt_output_dir = attempt_root / "models"
            attempt_diagnostics_dir = attempt_root / "results"
            attempt_output_dir.mkdir(parents=True, exist_ok=True)
            attempt_diagnostics_dir.mkdir(parents=True, exist_ok=True)

            attempted_configs.append(
                {
                    "expansion_factor": int(attempt_config["expansion_factor"]),
                    "k_sparse": int(attempt_config["k_sparse"]),
                }
            )
            input_dim = train_features.shape[1]
            hidden_dim = int(attempt_config["expansion_factor"]) * input_dim
            model = TopKSAE(input_dim=input_dim, hidden_dim=hidden_dim, k=int(attempt_config["k_sparse"]))
            artifacts = train_sae(
                model=model,
                train_features=train_features,
                val_features=val_features,
                config=attempt_config,
                device=device,
                output_dir=attempt_output_dir,
                diagnostics_dir=attempt_diagnostics_dir,
                normalization_mean=normalization_mean,
                normalization_std=normalization_std,
            )
            result = {
                "history_rows": artifacts.history_rows,
                "best_val_loss": artifacts.best_val_loss,
                "best_val_r2": artifacts.best_val_r2,
                "best_epoch": artifacts.best_epoch,
                "best_metrics": artifacts.best_metrics,
                "hidden_dim": hidden_dim,
                "k_sparse": int(attempt_config["k_sparse"]),
                "config": attempt_config,
            }
            if best_result is None or result["best_val_r2"] > best_result["best_val_r2"]:
                best_model = TopKSAE(input_dim=input_dim, hidden_dim=hidden_dim, k=int(attempt_config["k_sparse"]))
                best_result = result
                best_state_dict = {
                    key: value.detach().cpu().clone()
                    for key, value in artifacts.best_state_dict.items()
                }
                best_attempt_output_dir = attempt_output_dir
                best_attempt_diagnostics_dir = attempt_diagnostics_dir
            if result["best_val_r2"] >= 0.80:
                break

        assert best_model is not None
        assert best_result is not None
        assert best_state_dict is not None
        assert best_attempt_output_dir is not None
        assert best_attempt_diagnostics_dir is not None
        best_model.load_state_dict(best_state_dict)
        best_model.to(device)
        copy_attempt_artifacts(
            attempt_output_dir=best_attempt_output_dir,
            attempt_diagnostics_dir=best_attempt_diagnostics_dir,
            output_dir=output_dir,
            diagnostics_dir=diagnostics_dir,
        )

        best_model, analysis, revived_val_metrics, revival_info = revive_dead_neurons_post_training(
            model=best_model,
            normalized_train_features=train_features,
            val_features=val_features,
            train_dataset_ids=train_split.dataset_ids,
            train_row_indices=train_split.row_indices,
            dataset_id_order=train_dataset_ids,
            device=device,
            batch_size=int(config["batch_size"]),
            dead_threshold=float(config["dead_neuron_threshold"]),
        )

        train_loader = build_loader(
            features=train_features,
            batch_size=int(config["batch_size"]),
            shuffle=False,
            seed=int(config["random_seed"]),
        )
        final_train_metrics = evaluate_model(
            model=best_model,
            loader=train_loader,
            device=device,
            dead_threshold=float(config["dead_neuron_threshold"]),
        )
        final_metrics = {
            "train_loss": final_train_metrics["loss"],
            "val_loss": revived_val_metrics["loss"],
            "val_r2": revived_val_metrics["r2"],
            "L0": final_train_metrics["l0"],
            "dead_frac": float((analysis["activation_frequency"] < float(config["dead_neuron_threshold"])).mean()),
            "firing_frac": revived_val_metrics["firing_frac"],
        }

        torch.save(
            build_checkpoint_payload(
                model_state_dict=best_model.state_dict(),
                optimizer_state_dict=None,
                epoch=int(best_result["best_epoch"]),
                step=int(best_result["history_rows"][best_result["best_epoch"] - 1]["step"]),
                metrics=final_metrics,
                config=best_result["config"],
                input_dim=best_model.encoder.in_features,
                hidden_dim=best_model.encoder.out_features,
                k_sparse=best_model.k,
                normalization_mean=normalization_mean,
                normalization_std=normalization_std,
            ),
            output_dir / "best.pt",
        )
        torch.save(
            build_checkpoint_payload(
                model_state_dict=best_model.state_dict(),
                optimizer_state_dict=None,
                epoch=int(config["n_epochs"]),
                step=int(best_result["history_rows"][-1]["step"]),
                metrics=final_metrics,
                config=best_result["config"],
                input_dim=best_model.encoder.in_features,
                hidden_dim=best_model.encoder.out_features,
                k_sparse=best_model.k,
                normalization_mean=normalization_mean,
                normalization_std=normalization_std,
            ),
            output_dir / "final.pt",
        )

        manifest_df = pd.read_csv(config["manifest_path"])
        neuron_stats = save_neuron_stats(analysis, diagnostics_dir / "neuron_stats.csv")
        top_activations_dir = diagnostics_dir / "top_activations"
        top_activations_dir.mkdir(parents=True, exist_ok=True)
        for json_path in top_activations_dir.glob("neuron_*.json"):
            json_path.unlink()
        save_top_activations(
            analysis=analysis,
            manifest_df=manifest_df,
            output_dir=top_activations_dir,
        )
        write_diagnostics_report(
            output_path=diagnostics_dir / "diagnostics_report.md",
            history_rows=best_result["history_rows"],
            neuron_stats=neuron_stats,
            top_activations_dir=top_activations_dir,
            final_metrics=final_metrics,
            revival_info=revival_info,
        )

        if best_result["best_val_r2"] < 0.80:
            with (diagnostics_dir / "diagnostics_report.md").open("a", encoding="utf-8") as handle:
                handle.write(
                    "\n\n## Troubleshooting Attempts\n"
                    + "\n".join(
                        [
                            f"- expansion_factor={cfg['expansion_factor']}, k_sparse={cfg['k_sparse']}"
                            for cfg in attempted_configs
                        ]
                    )
                )

        print(
            f"Finished Task D training with final val R2={final_metrics['val_r2']:.4f} "
            f"dead_frac={final_metrics['dead_frac']:.4f} hidden_dim={best_result['hidden_dim']}"
        )
    finally:
        for temp_dir in temp_dirs:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
