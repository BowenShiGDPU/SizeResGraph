# SizeResGraph

Minimal PyTorch implementation for training and evaluating SizeResGraph on the released repeat-unit graph arrays.

SizeResGraph predicts H-capped GFN2-xTB HOMO-LUMO gaps from conjugated-polymer repeat-unit graphs. The model combines directed bond-message updates, atom-state aggregation, and a weak size-residual graph readout.

## Contents

- `src/sizeresgraph/`: model, data loader, metrics, and training utilities.
- `configs/train_example.yaml`: configuration template for a scaffold-disjoint training run.
- `scripts/train.py`: command-line entry point.
- `scripts/predict.py`: checkpoint prediction entry point.

## Expected Data

This code expects the separately released `graph_arrays.npz` file. The array file stores graph tensors and metadata aligned to `curated_repeat_units.csv`.

Required arrays:

- `node_features`
- `edge_index`
- `edge_features`
- `graph_node_start`
- `graph_node_count`
- `graph_edge_start`
- `graph_edge_count`
- `target`
- `split`
- `sample_id`

## Quick Start

```bash
python -m pip install -r requirements.txt
python scripts/train.py --config configs/train_example.yaml
```

The training script writes predictions, metrics, training history, and an optional checkpoint to the configured output directory.

## Reproducibility

All paths and hyperparameters are controlled by the YAML configuration. The training script fixes Python, NumPy, and PyTorch random states from `project.random_seed`, records dataset shapes, and logs each major processing step.

## License

This code is released under the MIT License.
