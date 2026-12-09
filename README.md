# SpecGradFilter

PyTorch implementation of **SpecGradFilter: A Spectral Gradient Filtering Framework for Taming Federated Heterogeneity** (IEEE TPAMI, 2026).

Liyang Yuan, Yibo Yang, Dandan Guo, Peter Richtarik, and Zhouchen Lin

[![Paper](https://img.shields.io/badge/Paper-IEEE%20TPAMI-blue)](https://doi.org/10.1109/TPAMI.2026.3747377)
[![arXiv](https://img.shields.io/badge/arXiv-2607.04189-b31b1b.svg)](https://arxiv.org/abs/2607.04189)

SpecGradFilter mitigates client drift in federated learning by suppressing low-frequency components of selected layer gradients. This repository supports FedAvg and SCAFFOLD, with FFT-based filtering and spatial-domain filtering variants.

## Installation

Tested with Python 3.12.4, PyTorch 2.2.0, CUDA 12.1, and torchvision 0.17.0.

```bash
pip install -r requirements.txt
```

For ViT experiments, additionally install `timm`:

```bash
pip install timm==1.0.19
```

```bash
git clone https://github.com/Yuanliyang/SpecGradFilter.git
cd SpecGradFilter
pip install -r requirements.txt
```

## Datasets and Models

CIFAR-10 and CIFAR-100 are downloaded automatically. Tiny ImageNet must be placed under `Data/Raw/tiny-imagenet-200/` with `train_list.txt` and `val_list.txt`, each containing relative image paths and integer class labels.

| Dataset | Supported models |
| --- | --- |
| CIFAR-10 / CIFAR-100 | ResNet20, ResNet18, WideResNet, DenseNet121, VGG, ViT, ResNet20_tiny |
| Tiny ImageNet | ResNet20_tiny, ResNet18, VGG |

Both IID and non-IID partitions are supported, including Dirichlet and Pathological splits. The non-IID sampler balances client sizes but may reuse samples across clients; use the same partition cache for fair comparisons.

## Quick Start

Run SpecGradFilter with SCAFFOLD on CIFAR-10 under Dirichlet non-IID partitioning ($\alpha=0.1$):

```bash
python train.py --non-iid --dataset CIFAR10 --model ResNet20 \
    --split-rule Dirichlet --split-coef 0.1 \
    --total-client 100 --active-ratio 0.1 \
    --method SCAFFOLD --optimizer gradientfft \
    --filter-type fft --filter-ratio 0.05 \
    --suppression-mode low --filter-scope conv
```

Run the corresponding SCAFFOLD baseline:

```bash
python train.py --non-iid --dataset CIFAR10 --model ResNet20 \
    --split-rule Dirichlet --split-coef 0.1 \
    --total-client 100 --active-ratio 0.1 \
    --method SCAFFOLD --optimizer sgd
```

Use `--method FedAvg` for FedAvg experiments, `--iid` for IID data, or `--cuda -1` for CPU execution. For a quick smoke test, append `--comm-rounds 1 --local-epochs 1`.

## Main Arguments

| Argument | Default | Description |
| --- | --- | --- |
| `--method` | `FedAvg` | FedAvg or SCAFFOLD |
| `--optimizer` | `sgd` | `sgd` or `gradientfft` |
| `--split-rule` | `Dirichlet` | Non-IID partition rule |
| `--split-coef` | `0.6` | Dirichlet concentration or Pathological class count |
| `--total-client` | `100` | Number of clients |
| `--active-ratio` | `0.1` | Client participation probability |
| `--comm-rounds` | `300` | Communication rounds |
| `--local-epochs` | `5` | Local training epochs |
| `--batchsize` | `50` | Local batch size |
| `--local-learning-rate` | `0.1` | Initial local learning rate |
| `--lr-decay` | `0.998` | Learning rate decay per round |
| `--weight-decay` | `0.001` | Weight decay |
| `--filter-type` | `fft` | `fft`, `pool`, or `gaussian` |
| `--filter-ratio` | `0.05` | Fraction of real FFT coefficients suppressed |
| `--suppression-mode` | `low` | `low` or `high` (FFT only) |
| `--filter-scope` | `all` | Layer selection, e.g., `conv` or `conv+classifier` |
| `--seed` | `20` | Random seed |
| `--cuda` | `0` | CUDA device index |

The filter ratio applies only to FFT filtering. Filtering uses a one-dimensional transform over each selected flattened gradient tensor.

For all available options:

```bash
python train.py --help
```

## Experiment Outputs

Results are saved in separate run directories under `logs/` by default:

- `config.json`: experiment configuration.
- `log.json`: training and test metrics.
- `best_model.pth`: checkpoint with the highest test accuracy.
- `last_model.pth`: latest saved server checkpoint.

Use `--output-dir` to change the output directory and `--save-client-models` or `--save-local-updates` to save optional client artifacts. Server checkpoints support evaluation, not exact training resumption.

## Citation

If you find this work useful in your research, please cite:

```bibtex
@article{yuan2026specgradfilter,
  title   = {{SpecGradFilter}: A Spectral Gradient Filtering Framework for Taming Federated Heterogeneity},
  author  = {Yuan, Liyang and Yang, Yibo and Guo, Dandan and Richtarik, Peter and Lin, Zhouchen},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year    = {2026},
  doi     = {10.1109/TPAMI.2026.3747377}
}
```
