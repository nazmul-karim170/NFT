<h1 align="center">Augmented Neural Fine-Tuning for Efficient Backdoor Purification</h1>

<p align="center">
  <img src="https://img.shields.io/badge/ECCV-2024-1f6feb" alt="ECCV 2024">
  <a href="https://arxiv.org/abs/2407.10052"><img src="https://img.shields.io/badge/arXiv-2407.10052-b31b1b.svg?logo=arXiv" alt="arXiv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT"></a>
</p>

<p align="center">
  <a href="https://nazmul-karim170.github.io/">Nazmul Karim</a><sup>*,1</sup>,
  Abdullah Al Arafat<sup>*,2</sup>,
  Umar Khalid<sup>1</sup>,
  Zhishan Guo<sup>2</sup>,
  Nazanin Rahnavard<sup>1</sup><br>
  <sup>1</sup>University of Central Florida &nbsp; <sup>2</sup>North Carolina State University &nbsp; <sup>*</sup>Equal contribution
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2407.10052"><b>Paper (arXiv)</b></a> |
  <a href="#citation"><b>BibTeX</b></a>
</p>

**TL;DR.** **NFT** (Neural mask Fine-Tuning) removes a backdoor without reverse-engineering the trigger. It freezes the backdoored model's weights and learns only **one scalar mask per neuron**, using a small clean set augmented with **MixUp**:
* **MixUp** replaces the adversarial trigger-search module that earlier defences need.
* Tuning **masks instead of weights** avoids overfitting when clean data is scarce.
* A **layer-wise lower bound** on the masks and an **ℓ1 mask regulariser** keep clean accuracy high.

NFT works even with **one clean sample per class**. It was evaluated on 14 attacks and 11 datasets covering image classification, object detection, action recognition, 3D point clouds and NLP. On CIFAR-10 it cuts ASR by **95.56%** on average while losing **1.81%** ACC (Table 1).

## Method

<p align="center"><img src="docs/assets/nft_method.svg" width="900" alt="NFT method overview"></p>

The final objective (paper Eq. 9) is

```
min_M  L_mix(θ ⊙ M, D_val) + η_c · ||M_0 − M||_1     s.t.  m_l^(i) ∈ [μ(l), 1],   μ(l) = α · exp(−β · l)
```

* `L_mix` is the MixUp cross-entropy on the clean validation set.
* `M_0 = 1` is the initial mask.
* `η_c = 5e-4 / n_c` decreases as the number of clean samples per class (`n_c`) grows.

In the code, the masks are per-channel scales on the BatchNorm layers (`Masked_BN2d` in `src/networks/mask_filter.py`). The mask bound is set by `--alpha` and `--beta`.

## Results

**Table 1 (CIFAR-10 block)** of the paper, copied exactly. Each cell is **ASR / ACC (%)**, and the attacks use a 10% poison rate.

| Attack | No Defense | ANP | I-BAU | AWM | FT-SAM | RNP | **NFT (ours)** |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Benign | 0 / 95.21 | 0 / 92.28 | 0 / 93.98 | 0 / 93.56 | 0 / 93.80 | 0 / 93.16 | **0 / 94.10** |
| Badnets | 100 / 92.96 | 4.87 / 85.92 | 2.84 / 85.96 | 5.72 / 87.85 | 4.34 / 86.17 | 2.75 / 88.46 | **1.74 / 90.82** |
| Blend | 100 / 94.11 | 4.77 / 87.61 | 3.81 / 89.10 | 5.53 / 90.84 | 2.13 / 88.93 | 0.91 / 91.53 | **0.31 / 93.17** |
| Troj-one | 100 / 89.57 | 3.78 / 82.18 | 5.47 / 86.20 | 6.91 / 87.24 | 5.41 / 86.45 | 3.84 / 87.39 | **1.64 / 87.71** |
| Troj-all | 100 / 88.33 | 3.91 / 81.95 | 5.53 / 84.89 | 6.82 / 85.94 | 4.42 / 84.60 | 4.02 / 85.80 | **1.79 / 87.10** |
| SIG | 100 / 88.64 | 1.04 / 81.92 | 0.37 / 83.60 | 4.12 / 83.57 | 0.90 / 85.38 | 0.51 / 86.46 | **0.12 / 87.16** |
| Dyn-one | 100 / 92.52 | 4.73 / 88.61 | 1.78 / 87.26 | 7.48 / 91.16 | 3.35 / 88.41 | 8.61 / 90.05 | **1.37 / 90.81** |
| Dyn-all | 100 / 92.61 | 4.28 / 88.32 | 2.19 / 84.51 | 7.30 / 89.74 | 2.46 / 87.72 | 10.57 / 90.28 | **1.42 / 91.53** |
| CLB | 100 / 92.78 | 0.83 / 87.41 | 1.41 / 85.07 | 5.78 / 86.70 | 1.89 / 84.18 | 6.12 / 90.38 | **1.04 / 90.37** |
| CBA | 93.20 / 90.17 | 27.80 / 83.79 | 45.11 / 85.63 | 36.12 / 85.05 | 38.81 / 85.58 | 17.72 / 86.40 | **21.60 / 87.97** |
| FBA | 100 / 90.78 | 7.95 / 82.90 | 66.70 / 87.42 | 10.66 / 87.35 | 22.31 / 87.06 | 9.48 / 87.63 | **6.21 / 88.56** |
| WaNet | 98.64 / 92.29 | 5.81 / 86.70 | 3.18 / 89.24 | 7.72 / 86.94 | 2.96 / 88.45 | 8.10 / 90.26 | **2.38 / 89.65** |
| ISSBA | 99.80 / 92.78 | 6.76 / 85.42 | 3.82 / 89.20 | 12.48 / 90.03 | 4.57 / 89.59 | 7.58 / 88.62 | **4.24 / 90.18** |
| LIRA | 99.25 / 92.15 | 7.34 / 87.41 | 4.51 / 89.61 | 6.13 / 88.50 | 3.86 / 89.22 | 11.83 / 87.59 | **1.53 / 90.57** |
| BPPA | 99.70 / 93.82 | 9.94 / 90.23 | 10.46 / 90.57 | 9.94 / 90.68 | 10.60 / 90.88 | 9.74 / 91.37 | **5.04 / 91.78** |
| **Avg. drop** | - | 92.63↓ / 5.94↓ | 88.10↓ / 4.66↓ | 91.21↓ / 3.71↓ | 92.61↓ / 4.26↓ | 92.06↓ / 2.95↓ | **95.56↓ / 1.81↓** |

<details>
<summary><b>Table 1 (ImageNet block)</b></summary>

| Attack | No Defense | ANP | I-BAU | AWM | FT-SAM | RNP | **NFT (ours)** |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Benign | 0 / 77.06 | 0 / 73.52 | 0 / 71.85 | 0 / 74.21 | 0 / 71.63 | 0 / 75.20 | **0 / 75.51** |
| Badnets | 99.24 / 74.53 | 5.91 / 69.37 | 6.31 / 66.28 | 2.87 / 69.46 | 4.18 / 69.44 | 7.58 / 70.49 | **3.61 / 70.96** |
| Troj-one | 99.21 / 74.02 | 7.63 / 69.15 | 7.73 / 67.14 | 5.74 / 69.35 | 2.86 / 70.62 | 2.94 / 72.17 | **3.16 / 72.37** |
| Troj-all | 97.58 / 74.45 | 9.18 / 69.86 | 7.54 / 68.20 | 6.02 / 69.64 | 3.27 / 69.85 | 4.81 / 71.45 | **2.68 / 72.13** |
| Blend | 100 / 74.42 | 6.43 / 70.20 | 7.79 / 68.51 | 7.45 / 68.61 | 8.15 / 68.91 | 5.69 / 70.24 | **3.83 / 71.52** |
| SIG | 94.66 / 74.69 | 1.23 / 69.82 | 4.28 / 66.08 | 5.37 / 70.02 | 3.47 / 69.74 | 4.36 / 70.73 | **2.94 / 72.36** |
| CLB | 95.08 / 74.14 | 6.71 / 69.19 | 4.37 / 66.41 | 7.64 / 69.70 | 3.50 / 69.32 | 9.44 / 71.52 | **3.05 / 72.25** |
| Dyn-one | 98.24 / 74.80 | 6.68 / 69.65 | 8.32 / 69.61 | 8.62 / 70.17 | 4.42 / 70.05 | 12.56 / 70.39 | **2.62 / 71.91** |
| Dyn-all | 98.56 / 75.08 | 13.49 / 70.18 | 9.82 / 68.92 | 12.68 / 70.24 | 4.81 / 69.90 | 14.18 / 69.47 | **3.77 / 71.62** |
| LIRA | 96.04 / 74.61 | 12.86 / 69.22 | 12.08 / 69.80 | 13.27 / 69.35 | 3.16 / 12.31 | 70.50 / 71.38 | **2.62 / 70.73** |
| WaNet | 97.60 / 74.48 | 6.34 / 68.34 | 5.67 / 67.23 | 6.31 / 70.02 | 4.42 / 66.82 | 7.78 / 71.62 | **4.71 / 71.63** |
| ISSBA | 98.23 / 74.38 | 7.61 / 68.42 | 4.50 / 67.92 | 8.21 / 69.51 | 3.35 / 68.02 | 9.74 / 70.81 | **2.06 / 70.67** |
| **Avg. drop** | - | 90.08↓ / 5.17↓ | 88.90↓ / 7.41↓ | 90.01↓ / 4.72↓ | 92.24↓ / 5.61↓ | 89.37↓ / 3.66↓ | **94.03↓ / 2.84↓** |

The LIRA row is copied as printed in the paper.
</details>

The paper also reports results for other settings:

| Setting | Paper table |
|---|---|
| Multi-label (object detection) | Table 2 |
| Action recognition | Table 3 |
| 3D point clouds | Table 4 |
| Runtime | Table 5 |
| Validation-set size | Table 7 |
| Tiny-ImageNet | Table 11 |
| GTSRB | Table 12 |
| Language generation | Table 13 |
| One-shot NFT | Table 16 |

<p align="center"><img src="assets/nft_results.png" width="850" alt="NFT results"></p>

<details>
<summary>t-SNE analysis (one-shot NFT and the mask regulariser)</summary>
<p align="center"><img src="assets/nft_tsne.png" width="850" alt="t-SNE"></p>
</details>

## Installation

```bash
git clone https://github.com/nazmul-karim170/NFT.git
cd NFT
conda create -n nft-env python=3.10 -y
conda activate nft-env
pip install -r requirements.txt   # torch, torchvision, numpy, scipy, tqdm, ...
```

`src/Remove_Backdoor.py` also imports `pandas`. If `pandas` is not already installed, run `pip install pandas`.

## Data preparation

* **CIFAR-10**: downloaded automatically by `torchvision` into `--data-dir` (default `../data`, relative to `src/`). Run all scripts from inside `src/`, because they read `./data/cifar_shuffle.txt` and `./trigger/`.
* **Other datasets used in the paper:**
  * [GTSRB](https://kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign/data)
  * [Tiny-ImageNet](https://www.kaggle.com/datasets/nikhilshingadiya/tinyimagenet200)
  * [ImageNet](https://www.kaggle.com/c/imagenet-object-localization-challenge/data)
  * [UCF-101](https://www.kaggle.com/datasets/pevogam/ucf101) and [HMDB51](https://www.kaggle.com/datasets/easonlll/hmdb51)
  * [MS-COCO](https://www.kaggle.com/datasets/sabahesaraki/2017-2017) and [Pascal VOC](https://www.kaggle.com/datasets/gopalbhattrai/pascal-voc-2012-dataset)
  * [ModelNet40](https://www.kaggle.com/datasets/balraj98/modelnet40-princeton-3d-object-dataset)
  * [WMT2014 En-De](https://www.kaggle.com/datasets/mohamedlotfy50/wmt-2014-english-german) and [OpenSubtitles2012](https://opus.nlpl.eu/OpenSubtitles/corpus/version/OpenSubtitles)

  For these datasets, change the data loader and the transforms in the scripts.

## Usage

> These commands come from the original README. They were **not re-run** for this documentation update.

### 1. Create benign or backdoored models (CIFAR-10)

```bash
cd src
# benign model
python train_backdoor_cifar.py --poison-type benign --output-dir /folder/to/save --gpuid 0
# Blend attack with a 10% poison rate
python train_backdoor_cifar.py --poison-type blend --poison-rate 0.10 --output-dir /folder/to/save --gpuid 0
```

The paper's settings for the other tasks:
* **GTSRB, Tiny-ImageNet, ImageNet:** use the same pipeline with dataset-specific trigger sizes, poison rates and transforms. The training hyper-parameters are in Tables 9 and 10. For ImageNet, start from the torchvision ResNet-50 weights and train on clean plus poisoned data for 20 epochs.
* **Action recognition:** [Video-Backdoor-Attack](https://github.com/ShihaoZhaoZSH/Video-Backdoor-Attack).
* **Object detection:** [SSD tutorial](https://github.com/sgrvinod/a-PyTorch-Tutorial-to-Object-Detection), with trigger selection and label poisoning from [Clean-Image Backdoor](https://openreview.net/pdf?id=rFQfjDC9Mt) (Algorithms 1 and 2).
* **3D point clouds:** [PCBA](https://github.com/zhenxianglance/PCBA).
* **Language generation:** [backdoor_nlg](https://github.com/ShannonAI/backdoor_nlg).

### 2. Purify with NFT

```bash
cd src
# remove the backdoor using 1% clean validation data
python Remove_Backdoor.py --poison-type blend --val-ratio 0.01 --checkpoint /path/to/backdoor/model.th --gpuid 0
```

The validation-size flag is `--val-ratio`. The previous README used `--val-frac`, which this script does not accept.

Main arguments, with their defaults:

| Flag | Default |
|---|---|
| `--lr` (mask learning rate) | 0.05 |
| `--nb-epochs` | 1000 iterations |
| `--epoch-aggregation` | 200 |
| `--alpha` and `--beta` (mask bound μ(l)) | 0.8 and 0.5 |

The algorithm is the same for every task. Only the MixUp variant changes:
* action recognition: [VideoMix](https://arxiv.org/abs/2012.03457);
* object detection: [MixUp for detection](https://arxiv.org/html/2303.10343v2);
* language generation: [SeqMix](https://aclanthology.org/2020.coling-main.305/).

## Pretrained models

No pretrained or backdoored checkpoints are released. Create them with step 1.

## Repository structure

```
NFT/
├── src/
│   ├── train_backdoor_cifar.py   # benign / backdoored model training (CIFAR-10)
│   ├── Remove_Backdoor.py        # NFT purification (MixUp + mask fine-tuning + mask regulariser)
│   ├── poison_cifar.py, data_loader.py, data/   # triggers, poisoning, loaders
│   ├── networks/                 # ResNets; mask_filter.py defines Masked_BN2d (neuron masks)
│   ├── config.py
│   └── trigger/                  # pre-computed trigger patterns
├── assets/                       # paper figures
└── docs/assets/nft_method.svg    # method diagram
```

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{karim2024augmented,
  title     = {Augmented Neural Fine-Tuning for Efficient Backdoor Purification},
  author    = {Karim, Nazmul and Arafat, Abdullah Al and Khalid, Umar and Guo, Zhishan and Rahnavard, Nazanin},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2024},
  eprint    = {2407.10052},
  archivePrefix = {arXiv}
}
```

The same metadata is in [`CITATION.cff`](CITATION.cff).

## Related work by the authors

* [FIP](https://github.com/nazmul-karim170/FIP): Fisher Information guided Purification against Backdoor Attacks (ACM CCS 2024).
* [Natural-Gradient-Finetuning-Trojan-Defense](https://github.com/nazmul-karim170/Natural-Gradient-Finetuning-Trojan-Defense): Efficient Backdoor Removal Through Natural Gradient Fine-tuning (arXiv:2306.17441).

## Acknowledgements

The masked-BatchNorm design and the training scaffolding build on [ANP](https://github.com/csdongxian/ANP_backdoor). The ResNet definitions come from [pytorch-cifar](https://github.com/kuangliu/pytorch-cifar). We thank the authors of these projects and of the attack and baseline implementations listed above.

## License

Released under the [MIT License](LICENSE).
