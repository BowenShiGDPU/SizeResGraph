# Release Files

## Code

- `src/sizeresgraph/model.py`: SizeResGraph architecture.
- `src/sizeresgraph/data.py`: graph-array loader and batching.
- `src/sizeresgraph/train.py`: training and evaluation loop.
- `src/sizeresgraph/metrics.py`: regression and low-gap retrieval metrics.
- `src/sizeresgraph/reproducibility.py`: random-state control.

## Configuration

- `configs/train_example.yaml`: example scaffold-disjoint training configuration.

## Scripts

- `scripts/train.py`: train and evaluate from `graph_arrays.npz`.
- `scripts/predict.py`: predict from a saved checkpoint.

