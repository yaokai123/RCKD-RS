# RCKD: Receptive-Field-Compensated Knowledge Distillation for Lightweight Learned Remote Sensing Image Compression

**Chunyu Tan, Kai Yao, Yang Wang, Yun Zhou, and Liming Zhang**

This repository contains the PyTorch training and evaluation code for RCKD. A frozen [DCAE](https://github.com/CVL-UESTC/DCAE) teacher guides three stages of a lightweight image codec during training. Only the student is needed for compression and decompression.

| File | Purpose |
| --- | --- |
| [codec.py](codec.py) | Student encoder, decoder, mean-scale hyperprior and entropy coding |
| [distillation.py](distillation.py) | Inverted residual projectors, efficient multi-scale attention (EMA), teacher-guided selection and dual-path loss |
| [train.py](train.py) | Training, validation and student checkpoint export |
| [test.py](test.py) | Fixed-crop evaluation, per-image JSON and dataset averages |
| [checks.py](checks.py) | CPU checks for selection, loss, schedule, checkpoints, entropy coding and crop reuse |

## Setup

Use Linux and Python 3.10. Install PyTorch and torchvision for your hardware. The example below uses CUDA 12.6. For CPU use, replace `cu126` with `cpu` and omit `--cuda` during training.

```bash
git clone https://github.com/yaokai123/RCKD-RS.git
cd RCKD-RS
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python checks.py
```

Training additionally requires the [official DCAE implementation](https://github.com/CVL-UESTC/DCAE/tree/e2525a00467cbc326045674c7e5e0f1d9964604b) and a trained DCAE checkpoint for the chosen operating point. The datasets, teacher source, trained weights and experimental image lists are external to this repository. Use trusted checkpoints.

```bash
git clone https://github.com/CVL-UESTC/DCAE.git ../DCAE
git -C ../DCAE checkout e2525a00467cbc326045674c7e5e0f1d9964604b
```

## Train

Prepare RGB images under `data/DOTA/train`, `data/DOTA/val` and `data/DOTA/test`. Subdirectories are supported. Supply a validation split for selecting the best checkpoint and reserve the test split for evaluation. Use `--val-split` to select a different validation folder. Images must be at least 256 pixels in both dimensions.

```bash
python train.py --dataset data/DOTA --teacher-root ../DCAE \
  --teacher-ckpt weights/dcae_0.013.pth --lambda 0.013 \
  --epochs 100 --batch-size 8 --workers 4 --seed 100 --cuda \
  --save-path checkpoints/dota_0.013
```

Each run uses a new or empty output directory. `best.pth` stores the student with the highest validation PSNR. `last.pth` stores the latest completed epoch. Both contain student weights and metadata for evaluation. `history.csv` records the distillation weight, temperature, validation PSNR and estimated bpp. For a rate–distortion curve, repeat training with a matching teacher checkpoint and a separate output directory for each λ in `0.0018, 0.0035, 0.0067, 0.013, 0.025, 0.050`.

### Method and defaults

- The student uses N = 192 and M = 320. Features from the first three encoder stages have 128, 192 and 256 channels at 1/2, 1/4 and 1/8 resolution. Each projector aligns to 320 channels, expands by a factor of two, applies depthwise convolution and eight-group EMA, and adds the projected response to the aligned input. Bilinear resizing matches the teacher latent grid.
- For each image, the teacher selects the top 50% of spatial positions by squared activation energy. Summing energy over those positions gives one ranking of 16 channels shared by all selected positions and all three stages. The local loss averages the 120 rank-weighted pairwise KL divergences using a shared learnable temperature initialized at 4 and bounded to [0.1, 10]. Smooth L1 covers the full feature maps.
- The student minimizes estimated bpp + λ × 255² × MSE on RGB tensors in [0, 1], plus a weighted sum of the three stage losses. Each stage uses 10 × local loss + global loss. For zero-based epoch e, the 100-epoch schedule uses β = (1 + cos(πe/99)) / 2.
- Training uses random 256 × 256 crops, Adam at 0.0001 for the student, projectors and log-temperature, gradient norm clipping at 1, and a separate Adam at 0.001 for entropy-bottleneck quantiles.

## Evaluate the student

The first command samples 100 DOTA images with seed 100 and writes a CSV manifest. To evaluate an existing image list, use `--manifest` from the first run onward. Reuse that list for every operating point and comparison. A seed alone cannot guarantee identical images across different directory layouts.

```bash
python test.py --input data/DOTA/test --checkpoint checkpoints/dota_0.013/best.pth \
  --manifest-out results/dota100.csv --count 100 --seed 100 --op-id 3 \
  --output results/dota_0.013_payload --real-bit --save

python test.py --input data/DOTA/test --checkpoint checkpoints/dota_0.013/best.pth \
  --manifest results/dota100.csv --count 100 --op-id 3 \
  --output results/dota_0.013_estimated
```

- The CSV requires unique `image_id` and `relative_path` entries. The evaluator checks any supplied dimensions and crop coordinates against the 256 × 256 center crop. For UC-Merced, prepare a stratified test set with 20% of each category and supply its manifest and count. A 256 × 256 source is evaluated in full.
- `--real-bit` measures the entropy-coded **y and z payloads** in bits per input pixel, excluding file headers. It times compression and decompression separately. Without this flag the evaluator estimates bpp from likelihoods and reports a single forward-pass time. All times are in seconds per image and include the first call. Compare operating points within the same rate mode.
- `--op-id` labels the operating point. The checkpoint determines the trained λ. For older student weights without this metadata, pass `--lambda`. Use a fresh output folder for each run.
- Each image produces a JSON record with its ID, operating point, rate, distortion and timing. `dataset_result.json` contains arithmetic means. PSNR and MS-SSIM use rounded 8-bit RGB values. The MS-SSIM dB summary is −10 log10(1 − mean MS-SSIM). Undefined or infinite scores and unavailable timings are encoded as JSON null. `--save` writes lossless PNG reconstructions.

## Acknowledgments

The student entropy model uses [CompressAI](https://github.com/InterDigitalInc/CompressAI). The teacher is [DCAE](https://github.com/CVL-UESTC/DCAE) by Lu et al. The projector uses [Efficient Multi-Scale Attention](https://github.com/YOLOonMe/EMA-attention-module) by Ouyang et al. Please follow the respective projects' terms when using their code or weights.
