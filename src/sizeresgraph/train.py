from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import load_config, resolve_path
from .data import GraphArrayDataset, GraphArrays, collate_graphs, load_graph_arrays
from .logging_utils import configure_logging
from .metrics import low_gap_metrics, low_gap_thresholds, regression_metrics
from .model import SizeResGraph, initialize_weights
from .reproducibility import seed_everything


LOGGER = logging.getLogger(__name__)


class NoamLikeScheduler:
    def __init__(self, optimizer: torch.optim.Optimizer, init_lr: float, max_lr: float, final_lr: float, warmup_epochs: float, total_epochs: int, steps_per_epoch: int) -> None:
        if steps_per_epoch <= 0:
            raise ValueError("steps_per_epoch must be positive")
        self.optimizer = optimizer
        self.init_lr = float(init_lr)
        self.max_lr = float(max_lr)
        self.final_lr = float(final_lr)
        self.warmup_steps = max(1, int(round(float(warmup_epochs) * float(steps_per_epoch))))
        self.total_steps = max(self.warmup_steps + 1, int(total_epochs) * int(steps_per_epoch))
        self.gamma = (self.final_lr / self.max_lr) ** (1.0 / float(self.total_steps - self.warmup_steps))
        self.step_index = 0
        self._set_lr(self.init_lr)

    def step(self) -> None:
        self.step_index += 1
        if self.step_index <= self.warmup_steps:
            fraction = float(self.step_index) / float(self.warmup_steps)
            value = self.init_lr + fraction * (self.max_lr - self.init_lr)
        else:
            decay_step = min(self.step_index - self.warmup_steps, self.total_steps - self.warmup_steps)
            value = self.max_lr * (self.gamma ** decay_step)
        self._set_lr(value)

    def _set_lr(self, value: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = float(value)


def train_from_config(config_path: str | Path) -> dict[str, Path]:
    config = load_config(config_path)
    output_dir = resolve_path(config_path, config["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(output_dir / "training.log", config["logging"]["level"], config["logging"]["format"])
    seed_everything(int(config["project"]["random_seed"]))

    graph_path = resolve_path(config_path, config["paths"]["graph_arrays"])
    graph_arrays = load_graph_arrays(graph_path)
    train_indices = graph_arrays.split_indices(config["data"]["train_value"])
    val_indices = graph_arrays.split_indices(config["data"]["validation_value"])
    test_indices = graph_arrays.split_indices(config["data"]["test_value"])
    target = graph_arrays.arrays[config["data"]["target_array"]].astype(np.float64)
    target_mean = float(target[train_indices].mean())
    target_std = float(target[train_indices].std())
    thresholds = low_gap_thresholds(target[train_indices], [float(x) for x in config["data"]["low_gap_quantiles"]])
    LOGGER.info(
        "Dataset loaded | graphs=%s | train=%s | val=%s | test=%s | node_dim=%s | edge_dim=%s | target_mean=%.6f | target_std=%.6f",
        graph_arrays.n_graphs,
        int(train_indices.shape[0]),
        int(val_indices.shape[0]),
        int(test_indices.shape[0]),
        graph_arrays.node_dim,
        graph_arrays.edge_dim,
        target_mean,
        target_std,
    )

    device = resolve_device(config["training"]["device"])
    model = SizeResGraph(graph_arrays.node_dim, graph_arrays.edge_dim, config["model"]).to(device)
    initialize_weights(model, str(config["model"].get("weight_initialization", "pytorch_default")))
    optimizer = make_optimizer(model, config["training"])
    random_seed = int(config["project"]["random_seed"])
    train_loader = make_loader(graph_arrays, train_indices, target_mean, target_std, int(config["training"]["batch_size"]), shuffle=True, random_seed=random_seed)
    val_loader = make_loader(graph_arrays, val_indices, target_mean, target_std, int(config["training"]["eval_batch_size"]), shuffle=False, random_seed=random_seed)
    scheduler = make_scheduler(optimizer, config["training"], len(train_loader))
    loss_function = make_loss(config["training"], target_std)

    best_state: dict[str, torch.Tensor] | None = None
    best_val_mae = math.inf
    best_epoch = 0
    stale_epochs = 0
    history_rows: list[dict[str, Any]] = []
    for epoch in range(1, int(config["training"]["max_epochs"]) + 1):
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, loss_function, device, float(config["training"].get("gradient_clip_norm", 0.0)))
        train_metrics = evaluate(model, train_loader, device, target_mean, target_std)["metrics"]
        val_result = evaluate(model, val_loader, device, target_mean, target_std)
        val_metrics = val_result["metrics"]
        row = {
            "epoch": epoch,
            "train_loss_scaled": train_loss,
            "train_mae": train_metrics["mae"],
            "val_mae": val_metrics["mae"],
            "val_rmse": val_metrics["rmse"],
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        history_rows.append(row)
        if val_metrics["mae"] < best_val_mae - float(config["training"]["early_stopping_min_delta"]):
            best_val_mae = float(val_metrics["mae"])
            best_epoch = epoch
            stale_epochs = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale_epochs += 1
        LOGGER.info(
            "Epoch | epoch=%s | train_loss=%.6f | train_mae=%.6f | val_mae=%.6f | best_val_mae=%.6f",
            epoch,
            train_loss,
            train_metrics["mae"],
            val_metrics["mae"],
            best_val_mae,
        )
        if stale_epochs >= int(config["training"]["patience"]):
            LOGGER.info("Early stopping | epoch=%s | best_epoch=%s | best_val_mae=%.6f", epoch, best_epoch, best_val_mae)
            break
    if best_state is None:
        raise RuntimeError("No checkpoint state was recorded")
    model.load_state_dict(best_state)
    model.to(device)

    all_indices = np.arange(graph_arrays.n_graphs, dtype=np.int64)
    all_loader = make_loader(graph_arrays, all_indices, target_mean, target_std, int(config["training"]["eval_batch_size"]), shuffle=False, random_seed=random_seed)
    predictions = predict(model, all_loader, device, target_mean, target_std, graph_arrays.n_graphs)
    test_metrics = evaluate_predictions(target[test_indices], predictions[test_indices], thresholds, [int(x) for x in config["data"]["top_k"]])

    paths = {
        "history": output_dir / "training_history.csv",
        "predictions": output_dir / "predictions.csv",
        "metrics": output_dir / "metrics.json",
    }
    write_history(paths["history"], history_rows)
    write_predictions(paths["predictions"], graph_arrays, predictions)
    with paths["metrics"].open("w", encoding="utf-8") as handle:
        json.dump({"best_epoch": best_epoch, "target_mean": target_mean, "target_std": target_std, "test": test_metrics}, handle, indent=2)
    if bool(config["training"].get("save_checkpoint", True)):
        paths["checkpoint"] = output_dir / "sizeresgraph.pt"
        torch.save({"model_state_dict": best_state, "model_config": config["model"], "target_mean": target_mean, "target_std": target_std}, paths["checkpoint"])
    LOGGER.info("Training complete | outputs=%s", {key: str(value) for key, value in paths.items()})
    return paths


def make_loader(graph_arrays: GraphArrays, indices: np.ndarray, target_mean: float, target_std: float, batch_size: int, shuffle: bool, random_seed: int) -> DataLoader:
    dataset = GraphArrayDataset(graph_arrays, indices, target_mean, target_std)
    generator = torch.Generator()
    generator.manual_seed(int(random_seed))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_graphs, generator=generator)


def resolve_device(value: str) -> torch.device:
    if str(value) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(str(value))


def make_optimizer(model: nn.Module, config: dict[str, Any]) -> torch.optim.Optimizer:
    name = str(config.get("optimizer", "adam")).lower()
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=float(config["learning_rate"]), weight_decay=float(config.get("weight_decay", 0.0)))
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=float(config["learning_rate"]), weight_decay=float(config.get("weight_decay", 0.0)))
    raise ValueError(f"Unsupported optimizer: {name}")


def make_scheduler(optimizer: torch.optim.Optimizer, config: dict[str, Any], steps_per_epoch: int) -> Any | None:
    schedule = str(config.get("lr_schedule", "constant")).lower()
    if schedule == "constant":
        return None
    if schedule == "noam":
        return NoamLikeScheduler(optimizer, float(config["init_lr"]), float(config["max_lr"]), float(config["final_lr"]), float(config["warmup_epochs"]), int(config["max_epochs"]), steps_per_epoch)
    raise ValueError(f"Unsupported lr_schedule: {schedule}")


def make_loss(config: dict[str, Any], target_std: float) -> nn.Module:
    loss_name = str(config.get("loss", "mse")).lower()
    if loss_name == "mse":
        return nn.MSELoss()
    if loss_name == "huber":
        return nn.HuberLoss(delta=float(config["huber_delta_ev"]) / float(target_std))
    raise ValueError(f"Unsupported loss: {loss_name}")


def train_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, scheduler: Any | None, loss_function: nn.Module, device: torch.device, gradient_clip_norm: float) -> float:
    model.train()
    total_loss = 0.0
    total_n = 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(batch)
        target = batch.y.view(-1)
        loss = loss_function(prediction, target)
        loss.backward()
        if gradient_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=gradient_clip_norm)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        n_items = int(target.numel())
        total_loss += float(loss.detach().cpu()) * n_items
        total_n += n_items
    if total_n == 0:
        raise ValueError("Training loader is empty")
    return total_loss / total_n


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, target_mean: float, target_std: float) -> dict[str, Any]:
    model.eval()
    y_true: list[np.ndarray] = []
    y_pred: list[np.ndarray] = []
    for batch in loader:
        batch = batch.to(device)
        y_pred.append((model(batch).detach().cpu().numpy() * target_std) + target_mean)
        y_true.append((batch.y.view(-1).detach().cpu().numpy() * target_std) + target_mean)
    true_array = np.concatenate(y_true)
    pred_array = np.concatenate(y_pred)
    return {"metrics": regression_metrics(true_array, pred_array), "y_true": true_array, "y_pred": pred_array}


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device, target_mean: float, target_std: float, n_graphs: int) -> np.ndarray:
    model.eval()
    predictions = np.full(n_graphs, np.nan, dtype=np.float64)
    for batch in loader:
        batch = batch.to(device)
        pred = (model(batch).detach().cpu().numpy() * target_std) + target_mean
        predictions[batch.graph_index.detach().cpu().numpy()] = pred
    if np.isnan(predictions).any():
        raise ValueError("Prediction array contains missing values")
    return predictions


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, thresholds: dict[str, float], top_k: list[int]) -> dict[str, float]:
    result = regression_metrics(y_true, y_pred)
    result.update(low_gap_metrics(y_true, y_pred, thresholds, top_k))
    return result


def write_history(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("No training history rows to write")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_predictions(path: Path, graph_arrays: GraphArrays, predictions: np.ndarray) -> None:
    fieldnames = ["sample_id", "split", "target_gap_ev", "predicted_gap_ev", "absolute_error_ev"]
    sample_id = graph_arrays.arrays["sample_id"].astype(str)
    split = graph_arrays.arrays["split"].astype(str)
    target = graph_arrays.arrays["target"].astype(float)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index in range(graph_arrays.n_graphs):
            writer.writerow(
                {
                    "sample_id": sample_id[index],
                    "split": split[index],
                    "target_gap_ev": f"{target[index]:.12g}",
                    "predicted_gap_ev": f"{predictions[index]:.12g}",
                    "absolute_error_ev": f"{abs(predictions[index] - target[index]):.12g}",
                }
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SizeResGraph on released graph arrays.")
    parser.add_argument("--config", required=True, help="Path to the YAML configuration file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_from_config(args.config)


if __name__ == "__main__":
    main()
