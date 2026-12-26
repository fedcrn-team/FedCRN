# FedCRN

Minimal research implementation of cluster-routed neighbor supervision for federated negative-unlabeled learning. This snapshot covers FedCRN training and evaluation on five image datasets. It contains only the proposed method, configuration files and data loaders.

## Quick start

Use a fresh Python 3.10 environment. The dependency versions match the CPU smoke-test environment. For full experiments install the matching CUDA build of PyTorch and torchvision.

    python -m pip install -r requirements.txt
    python train.py --smoke

The smoke test trains three simulated clients on synthetic images for two rounds and exercises a teacher refresh and a pool update. The printed synthetic scores serve only to check execution.

## PathMNIST

Place the original 28×28 MedMNIST archive at data/medmnist/pathmnist.npz. Start a 50-round run on a CUDA device from this directory.

    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
    python train.py --dataset pathmnist --data data --alpha 0.50

The other dataset names are octmnist and dermamnist (same archive layout), cifar10 (extracted Python batches in data/cifar10/cifar-10-batches-py), and fashion-mnist (uncompressed IDX files in data/fashion-mnist). Use the original trusted dataset distributions. Choose alpha from 0.25, 0.50 and 0.75.

## Implementation

- data.py generates client partitions and review masks.
- model.py defines the ResNet-18 encoder, projections, training views and aggregation.
- guidance.py builds prototypes, routes predictions and maintains the pseudo-label pool.
- train.py optimizes the two-view observation loss, adds soft supervision after warm-up and reports global accuracy and mean client non-query accuracy as fractions.

The default settings use a two-view forward pass throughout. Ratio and contrastive loss weights are zero except during the first 20 rounds of DermaMNIST at alpha 0.25 and 0.50. These settings reflect the selected experimental runs. The compact training entry point has been smoke-tested only. Full benchmark scores have not been independently reproduced with this snapshot.
