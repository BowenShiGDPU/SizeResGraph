from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import GraphArrayDataset, collate_graphs, load_graph_arrays
from .model import SizeResGraph
from .train import resolve_device


@torch.no_grad()
def predict_from_checkpoint(graph_arrays_path: str | Path, checkpoint_path: str | Path, output_path: str | Path, device_name: str = "auto", batch_size: int = 256) -> None:
    graph_arrays = load_graph_arrays(graph_arrays_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model = SizeResGraph(graph_arrays.node_dim, graph_arrays.edge_dim, checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    device = resolve_device(device_name)
    model.to(device)
    model.eval()

    indices = np.arange(graph_arrays.n_graphs, dtype=np.int64)
    dataset = GraphArrayDataset(graph_arrays, indices, float(checkpoint["target_mean"]), float(checkpoint["target_std"]))
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, collate_fn=collate_graphs)
    predictions = np.full(graph_arrays.n_graphs, np.nan, dtype=np.float64)
    for batch in loader:
        batch = batch.to(device)
        pred = (model(batch).detach().cpu().numpy() * float(checkpoint["target_std"])) + float(checkpoint["target_mean"])
        predictions[batch.graph_index.detach().cpu().numpy()] = pred

    sample_id = graph_arrays.arrays["sample_id"].astype(str)
    split = graph_arrays.arrays["split"].astype(str)
    target = graph_arrays.arrays["target"].astype(float)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample_id", "split", "target_gap_ev", "predicted_gap_ev"])
        writer.writeheader()
        for index in range(graph_arrays.n_graphs):
            writer.writerow(
                {
                    "sample_id": sample_id[index],
                    "split": split[index],
                    "target_gap_ev": f"{target[index]:.12g}",
                    "predicted_gap_ev": f"{predictions[index]:.12g}",
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict SizeResGraph gaps from a saved checkpoint.")
    parser.add_argument("--graph-arrays", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    predict_from_checkpoint(args.graph_arrays, args.checkpoint, args.output, args.device, args.batch_size)


if __name__ == "__main__":
    main()

