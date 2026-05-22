from __future__ import annotations

from typing import Any

import torch
from torch import nn


class DirectedBondMessageEncoder(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int, depth: int, dropout: float, bias: bool) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")
        self.depth = int(depth)
        self.dropout = nn.Dropout(float(dropout))
        self.edge_input = nn.Linear(node_dim + edge_dim, hidden_dim, bias=bool(bias))
        self.edge_update = nn.Linear(hidden_dim, hidden_dim, bias=bool(bias))
        self.atom_output = nn.Linear(node_dim + hidden_dim, hidden_dim)
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        source = edge_index[0]
        target = edge_index[1]
        if int(edge_attr.shape[0]) % 2 != 0:
            raise ValueError("directed bond edges must be stored as paired forward/reverse edges")
        initial_message = self.activation(self.edge_input(torch.cat([x[source], edge_attr], dim=1)))
        message = initial_message
        reverse_index = torch.arange(message.shape[0], device=message.device) ^ 1
        for _ in range(self.depth - 1):
            incoming = torch.zeros(x.shape[0], message.shape[1], device=message.device, dtype=message.dtype)
            incoming.index_add_(0, target, message)
            next_message = incoming[source] - message[reverse_index]
            message = self.edge_update(next_message)
            message = self.activation(initial_message + message)
            message = self.dropout(message)
        incoming_final = torch.zeros(x.shape[0], message.shape[1], device=message.device, dtype=message.dtype)
        incoming_final.index_add_(0, target, message)
        return self.dropout(self.activation(self.atom_output(torch.cat([x, incoming_final], dim=1))))


class FeedForwardHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("ffn_num_layers must be at least 1")
        if num_layers == 1:
            self.layers = nn.Identity()
            readout_dim = input_dim
        else:
            blocks: list[nn.Module] = []
            current_dim = input_dim
            for _ in range(num_layers - 1):
                blocks.extend([nn.Dropout(float(dropout)), nn.Linear(current_dim, hidden_dim), nn.ReLU()])
                current_dim = hidden_dim
            self.layers = nn.Sequential(*blocks)
            readout_dim = hidden_dim
        self.readout = nn.Sequential(nn.Dropout(float(dropout)), nn.Linear(readout_dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.readout(self.layers(x)).view(-1)


class SizeResGraph(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, config: dict[str, Any]) -> None:
        super().__init__()
        hidden_dim = int(config["hidden_dim"])
        self.readout = str(config.get("readout", "weak_size_residual"))
        self.aggregation_norm = float(config.get("aggregation_norm", 100.0))
        self.size_residual_scale = float(config.get("size_residual_scale", 0.10))
        if self.readout != "weak_size_residual":
            raise ValueError(f"Unsupported readout: {self.readout}")
        if self.aggregation_norm <= 0:
            raise ValueError("aggregation_norm must be positive")
        if self.size_residual_scale <= 0:
            raise ValueError("size_residual_scale must be positive")
        self.encoder = DirectedBondMessageEncoder(
            node_dim=node_dim,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            depth=int(config["depth"]),
            dropout=float(config["dropout"]),
            bias=bool(config.get("message_bias", False)),
        )
        self.head = FeedForwardHead(
            input_dim=hidden_dim,
            hidden_dim=int(config["ffn_hidden_dim"]),
            num_layers=int(config["ffn_num_layers"]),
            dropout=float(config["dropout"]),
        )

    def forward(self, batch: Any) -> torch.Tensor:
        atom_state = self.encoder(batch.x, batch.edge_index, batch.edge_attr)
        graph_state = self._pool(atom_state, batch.batch, int(batch.num_graphs))
        return self.head(graph_state)

    def _pool(self, atom_state: torch.Tensor, batch_index: torch.Tensor, num_graphs: int) -> torch.Tensor:
        pooled = torch.zeros(num_graphs, atom_state.shape[1], dtype=atom_state.dtype, device=atom_state.device)
        pooled.index_add_(0, batch_index, atom_state)
        counts = torch.bincount(batch_index, minlength=num_graphs).clamp_min(1).to(atom_state.dtype).unsqueeze(1)
        mean_pool = pooled / counts
        normalized_sum = pooled / self.aggregation_norm
        return mean_pool + self.size_residual_scale * normalized_sum


def initialize_weights(model: nn.Module, mode: str) -> None:
    if mode == "pytorch_default":
        return
    if mode != "xavier_normal":
        raise ValueError(f"Unsupported weight initialization: {mode}")
    for name, parameter in model.named_parameters():
        if parameter.dim() == 1:
            parameter.data.zero_()
        else:
            nn.init.xavier_normal_(parameter)

