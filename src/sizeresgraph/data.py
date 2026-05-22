from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


REQUIRED_ARRAYS = [
    "node_features",
    "edge_index",
    "edge_features",
    "graph_node_start",
    "graph_node_count",
    "graph_edge_start",
    "graph_edge_count",
    "target",
    "split",
    "sample_id",
]


@dataclass
class GraphArrays:
    arrays: dict[str, np.ndarray]

    @property
    def n_graphs(self) -> int:
        return int(self.arrays["target"].shape[0])

    @property
    def node_dim(self) -> int:
        return int(self.arrays["node_features"].shape[1])

    @property
    def edge_dim(self) -> int:
        return int(self.arrays["edge_features"].shape[1])

    def split_indices(self, split_value: str) -> np.ndarray:
        split = self.arrays["split"].astype(str)
        indices = np.flatnonzero(split == str(split_value))
        if indices.size == 0:
            raise ValueError(f"No graphs found for split={split_value!r}")
        return indices.astype(np.int64)


@dataclass
class GraphBatch:
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    batch: torch.Tensor
    y: torch.Tensor
    graph_index: torch.Tensor
    num_graphs: int

    def to(self, device: torch.device) -> "GraphBatch":
        return GraphBatch(
            x=self.x.to(device),
            edge_index=self.edge_index.to(device),
            edge_attr=self.edge_attr.to(device),
            batch=self.batch.to(device),
            y=self.y.to(device),
            graph_index=self.graph_index.to(device),
            num_graphs=self.num_graphs,
        )


class GraphArrayDataset(Dataset[dict[str, Any]]):
    def __init__(self, graph_arrays: GraphArrays, indices: np.ndarray, target_mean: float, target_std: float) -> None:
        self.graph_arrays = graph_arrays
        self.indices = indices.astype(np.int64, copy=True)
        self.target_mean = float(target_mean)
        self.target_std = float(target_std)
        if not np.isfinite(self.target_std) or self.target_std <= 0:
            raise ValueError(f"target_std must be positive, got {self.target_std}")

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def __getitem__(self, item: int) -> dict[str, Any]:
        graph_index = int(self.indices[item])
        arrays = self.graph_arrays.arrays
        node_start = int(arrays["graph_node_start"][graph_index])
        node_stop = node_start + int(arrays["graph_node_count"][graph_index])
        edge_start = int(arrays["graph_edge_start"][graph_index])
        edge_stop = edge_start + int(arrays["graph_edge_count"][graph_index])
        target = float(arrays["target"][graph_index])
        return {
            "x": torch.from_numpy(arrays["node_features"][node_start:node_stop].astype(np.float32, copy=False)),
            "edge_index": torch.from_numpy(arrays["edge_index"][:, edge_start:edge_stop].astype(np.int64, copy=False)),
            "edge_attr": torch.from_numpy(arrays["edge_features"][edge_start:edge_stop].astype(np.float32, copy=False)),
            "y": torch.tensor([(target - self.target_mean) / self.target_std], dtype=torch.float32),
            "graph_index": graph_index,
        }


def load_graph_arrays(path: str | Path) -> GraphArrays:
    graph_path = Path(path)
    if not graph_path.exists():
        raise FileNotFoundError(f"Graph array file does not exist: {graph_path}")
    arrays = dict(np.load(graph_path, allow_pickle=False))
    missing = sorted(set(REQUIRED_ARRAYS) - set(arrays))
    if missing:
        raise ValueError(f"Graph array file is missing required arrays: {missing}")
    _validate_graph_arrays(arrays)
    return GraphArrays(arrays=arrays)


def _validate_graph_arrays(arrays: dict[str, np.ndarray]) -> None:
    n_graphs = int(arrays["target"].shape[0])
    if arrays["graph_node_start"].shape[0] != n_graphs:
        raise ValueError("graph_node_start length must match target length")
    if arrays["graph_edge_start"].shape[0] != n_graphs:
        raise ValueError("graph_edge_start length must match target length")
    if arrays["node_features"].shape[0] != int(arrays["graph_node_count"].sum()):
        raise ValueError("node feature row count does not match graph_node_count")
    if arrays["edge_features"].shape[0] != int(arrays["graph_edge_count"].sum()):
        raise ValueError("edge feature row count does not match graph_edge_count")
    if arrays["edge_index"].shape[1] != arrays["edge_features"].shape[0]:
        raise ValueError("edge_index width does not match edge feature row count")


def collate_graphs(items: list[dict[str, Any]]) -> GraphBatch:
    x_blocks: list[torch.Tensor] = []
    edge_blocks: list[torch.Tensor] = []
    edge_attr_blocks: list[torch.Tensor] = []
    batch_blocks: list[torch.Tensor] = []
    y_blocks: list[torch.Tensor] = []
    graph_indices: list[int] = []
    node_offset = 0
    for batch_index, item in enumerate(items):
        x = item["x"]
        edge_index = item["edge_index"]
        x_blocks.append(x)
        edge_blocks.append(edge_index + node_offset)
        edge_attr_blocks.append(item["edge_attr"])
        batch_blocks.append(torch.full((x.shape[0],), batch_index, dtype=torch.long))
        y_blocks.append(item["y"])
        graph_indices.append(int(item["graph_index"]))
        node_offset += int(x.shape[0])
    return GraphBatch(
        x=torch.cat(x_blocks, dim=0),
        edge_index=torch.cat(edge_blocks, dim=1),
        edge_attr=torch.cat(edge_attr_blocks, dim=0),
        batch=torch.cat(batch_blocks, dim=0),
        y=torch.cat(y_blocks, dim=0),
        graph_index=torch.tensor(graph_indices, dtype=torch.long),
        num_graphs=len(items),
    )

