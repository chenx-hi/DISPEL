# DISPEL

This repository contains the implementation for **Discretize First, Propagate Later: Revisiting Text-Free Multi-Domain Graph Foundation Models**.

DISPEL learns discrete graph tokens without text features and adapts the pretrained model to node classification, graph classification, and link classification tasks under few-shot settings.

## Environment

The code is written in Python and depends on PyTorch and PyTorch Geometric.

Required packages:

```bash
pip install torch numpy scikit-learn
pip install torch-geometric ogb
```

Please install the PyTorch/PyTorch Geometric builds that match your CUDA version. The experiments can also be run on CPU, but GPU execution is recommended.

## Directory Layout

```text
DISPEL/
  config.py                         # command-line arguments and default settings
  main.py                           # training entry point
  run.sh                            # leave-one-dataset-out 1-to-10-shot script
  cores/                            # tokenizer, encoder, and pretraining losses
  data/                             # dataset loading and few-shot splits
  downstream/                       # downstream adapters and trainers
  utils/                            # logging, checkpoints, and runtime utilities
  datasets/                         # downloaded datasets, created at runtime if needed
  checkpoints/                      # saved pretrained checkpoints
  result/                           # downstream CSV results
```

## Data

By default, datasets are read from:

```text
./datasets
```

The path can be changed with `--root`. Supported datasets include `PubMed`, `Reddit`, `FB15k_237`, `HIV`, and `PROTEINS`, which are used by the provided experiment script.

## Running Single Experiments

Run from the `DISPEL` directory:

Node classification example on `Reddit`:

```bash
python main.py \
  --root ./datasets \
  --pretrain_single_graph_data PubMed FB15k_237 \
  --pretrain_multi_graph_data HIV PROTEINS \
  --data_name Reddit \
  --task_type node_cls \
  --metric acc \
  --k_shot 1
```

Graph classification example on `PROTEINS`:

```bash
python main.py \
  --root ./datasets \
  --pretrain_single_graph_data PubMed Reddit FB15k_237 \
  --pretrain_multi_graph_data HIV \
  --data_name PROTEINS \
  --task_type graph_cls \
  --metric auc \
  --k_shot 1
```

Link classification example on `FB15k_237`:

```bash
python main.py \
  --root ./datasets \
  --pretrain_single_graph_data PubMed Reddit \
  --pretrain_multi_graph_data HIV PROTEINS \
  --data_name FB15k_237 \
  --task_type link_cls \
  --metric acc \
  --k_shot 1
```

The current entry point trains the tokenizer/encoder and then runs downstream adaptation using the provided arguments.

## Running Leave-One-Dataset-Out Experiments

The script `run.sh` runs leave-one-dataset-out experiments for 1-shot through 10-shot settings:

```bash
bash run.sh
```

To use a different Python executable or data directory:

```bash
PYTHON_BIN=python DATA_ROOT=./datasets bash run.sh
```

The script evaluates the following downstream datasets:

```text
PubMed, Reddit, PROTEINS, HIV, FB15k_237
```

## Important Arguments

- `--root`: dataset root directory.
- `--pretrain_single_graph_data`: single-graph datasets used for pretraining.
- `--pretrain_multi_graph_data`: multi-graph datasets used for pretraining.
- `--data_name`: downstream dataset.
- `--task_type`: one of `node_cls`, `graph_cls`, or `link_cls`.
- `--metric`: one of `acc` or `auc`.
- `--k_shot`: number of labeled examples per class or relation.
- `--num_trials`: number of few-shot trials.
- `--token_representation`: one of `multi_hot`, `soft_latent`, or `svd`.
- `--target_sparsity`: target token sparsity for the discrete representation.
- `--propagation_steps`: number of propagation steps in downstream adaptation.

## Outputs

Pretrained checkpoints are saved under:

```text
checkpoints/pretrain/
```

Logs are saved under:

```text
logs/
```

Downstream results are saved as CSV files under:

```text
result/
```