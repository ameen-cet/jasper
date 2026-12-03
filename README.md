# JASPER: Joint Audio and Speech Pre-trained Encoder Representations

[![SLT 2026](https://img.shields.io/badge/IEEE%20SLT-2026-blue.svg)](#citation)
[![arXiv](https://img.shields.io/badge/arXiv-2609.27260-b31b1b.svg)](https://arxiv.org/abs/2609.27260)

**Accepted at IEEE Spoken Language Technology Workshop (SLT) 2026.**

**Geeth George\*, Ameenudeen P E\*, Hrishikesh H Pillai, Sriram Ganapathy**
LEAP Laboratory, Department of Electrical Engineering, Indian Institute of Science, Bangalore, India
\*Equal contribution

This repository has the model code, a feature extraction script and the results of JASPER, a single self-supervised
encoder for speech, sound and music that runs on the raw waveform.

## About the paper

Self-supervised learning (SSL) for audio has grown along two separate tracks. Speech models such as wav2vec 2.0 and
HuBERT predict targets in the **time domain** and are strong on content and speaker tasks. Audio models such as SSAST,
BEATs and ATST learn **time-frequency** patterns from spectrogram patches and are strong on sound events and music.
Each kind transfers poorly to the other domain.

JASPER closes this gap inside one waveform encoder. It keeps HuBERT-style masked prediction of temporal units and adds a
**spectral prediction objective**: from the same masked waveform latents, the encoder also predicts discrete units of
time-aligned log-Mel spectrogram patches. The spectrogram is used only to build training targets, so at inference
JASPER takes the waveform alone.

Contributions:

1. A unified SSL encoder that combines waveform-based temporal learning with spectrogram-based spectral learning.
2. **Long-context masking**: whole 160 ms segments of the waveform latents are masked, so the encoder must infer the
   missing content from broad context.
3. A **spectral prediction objective** for a waveform encoder, using time-aligned log-Mel patch targets; no
   spectrogram is needed at inference.
4. Evaluation as a universal audio encoder on speech, sound, music, phoneme recognition, ASR, the X-ARES benchmark and
   audio-LLM tasks (XARES-LLM).

<p align="center"><img src="figures/architecture.png" width="100%" alt="JASPER architecture"></p>

## Method

- **Encoder.** 8 s of 16 kHz audio pass through a convolutional feature extractor (total stride 320), giving
  N<sub>t</sub> = 400 latents at 50 Hz (20 ms). A convolutional positional embedding and a 12-layer Transformer
  (768-d, 12 heads) follow. The encoder has 94.4M parameters.
- **Long-context masking.** The latents are split into non-overlapping windows of 160 ms (P = 8 frames, K = 50
  windows). Each window is masked with probability 0.6; if a window is masked, the next one is also masked with
  probability 0.2.
- **Temporal loss L<sub>t</sub>.** K-means pseudo-labels (V<sub>t</sub> = 500) for every 20 ms frame, predicted at
  the masked frames with a cross-entropy loss.
- **Spectral loss L<sub>s</sub>.** A 128-bin log-Mel spectrogram (25 ms window, 10 ms hop, F = 800 frames) is cut
  into N = 50 time segments of 16 frames, each split along frequency into R = 8 square 16 x 16 patches. Each patch is
  quantised with K-means (V<sub>s</sub> = 500). The frame embeddings of a masked window are mean-pooled and R = 8
  linear heads predict the 8 patch labels of the aligned segment.
- **Total loss.** L = λ L<sub>t</sub> + (1 − λ) L<sub>s</sub>, with λ = 0.01 (a strong spectral weight works best).
- **Pre-training.** Two regimes, 200 h and 2000 h, each half LibriSpeech and half AudioSet. The encoder is first
  initialised with temporal-only targets, then trained jointly on both objectives for 1M steps (AdamW, weight decay
  0.05, constant learning rate 2e-5, betas 0.9 / 0.98).

## Results

All results use frozen encoders.

### Same data, same number of steps (accuracy %)

All three models are pre-trained on the same data for the same number of steps. SSAST uses an MLM-style loss for a
fair comparison.

| Setup | Model | ESC-50 | US8k | GTZAN | FMA-small | IEMOCAP | VoxCeleb1 | SPCV2 | CREMA-D | LibriCount |
|---|---|---|---|---|---|---|---|---|---|---|
| 200 h | SSAST+MLM | 77.65 | 78.46 | 80.08 | **53.75** | 60.49 | 32.19 | 78.89 | 54.60 | **68.77** |
| 200 h | HuBERT | 66.10 | 70.05 | 79.88 | 48.12 | 59.91 | 28.83 | 84.82 | 60.35 | 68.18 |
| 200 h | **JASPER** | **83.55** | **78.84** | **89.69** | 52.50 | **65.02** | **53.93** | **92.80** | **70.01** | 66.91 |
| 2000 h | SSAST+MLM | 85.50 | **84.27** | 91.29 | 49.11 | 62.05 | 47.95 | 82.03 | 70.49 | 70.73 |
| 2000 h | HuBERT | 80.55 | 78.42 | 91.89 | 49.25 | 66.27 | 64.56 | **95.55** | 68.46 | 67.55 |
| 2000 h | **JASPER** | **88.05** | 83.66 | **91.99** | **53.75** | **68.76** | **91.18** | 94.78 | **76.89** | **72.13** |

### Comparison with public encoders (accuracy %)

Released checkpoints of each model, trained on their own data, evaluated with the same protocol.

| Model | Params | Data (h) | ESC-50 | US8k | GTZAN | FMA | IEMOCAP | VoxC1 | SPCV2 | Avg |
|---|---|---|---|---|---|---|---|---|---|---|
| HuBERT | 95M | 1k | 77.45 | 77.61 | 74.00 | 42.25 | 68.30 | 86.68 | 96.10 | 74.63 |
| SSAST | 89M | 5.8k | 37.85 | 54.87 | 77.10 | 49.38 | 55.21 | 15.62 | 37.87 | 46.84 |
| BEATs | 91M | 5.8k | 92.45 | 83.21 | 89.01 | **58.13** | 67.61 | 56.84 | 92.30 | 77.08 |
| EnCodecMAE | 86.6M | 11k | 88.25 | 85.42 | 87.10 | 56.20 | 67.80 | 71.65 | **97.30** | 79.10 |
| USAD | 94M | 161k | 87.45 | 84.09 | 87.05 | 54.63 | **70.61** | 69.85 | 96.65 | 78.62 |
| ATST | 86M | 5.3k | **92.90** | **87.60** | 90.01 | 55.25 | 67.79 | 68.29 | 92.53 | 79.20 |
| ULTRAS | 85.6M | 2k | 91.15 | 86.07 | **92.59** | 55.62 | 67.78 | 73.55 | 95.10 | 80.27 |
| **JASPER** | 94.4M | 2k | 88.05 | 83.66 | 91.99 | 53.75 | 68.76 | **91.18** | 94.78 | **81.74** |

### Phoneme recognition and ASR (lower is better)

PER: linear CTC probe. CER / WER: BiLSTM decoder trained on LibriSpeech train-clean-100.

| Model | Pre-training data | PER TIMIT | PER LibriSpeech | CER | WER |
|---|---|---|---|---|---|
| HuBERT (official) | 1000 h LibriSpeech | **11.9** | 7.1 | **2.4** | **8.5** |
| HuBERT (ours) | 2000 h speech + audio | 13.0 | 7.8 | 3.7 | 12.4 |
| **JASPER** | 2000 h speech + audio | **11.9** | **6.9** | 3.3 | 10.9 |

### Loss weight λ (200 h, accuracy %)

| λ | ESC-50 | US8k | GTZAN | IEMOCAP | VoxC1 | SPCV2 |
|---|---|---|---|---|---|---|
| **0.01** | **83.55** | **78.84** | **89.69** | **65.02** | **53.93** | **92.80** |
| 0.25 | 82.10 | 78.05 | 88.99 | 63.85 | 53.12 | 91.95 |
| 0.50 | 80.30 | 77.83 | 88.89 | 63.46 | 51.23 | 91.23 |
| 0.75 | 79.70 | 76.65 | 88.99 | 63.19 | 51.67 | 91.14 |

### X-ARES benchmark (weighted average over tasks)

Baseline numbers are from the official X-ARES benchmark.

| Model | MLP | k-NN |
|---|---|---|
| ATST-Clip | 0.481 | 0.433 |
| ATST-Frame | 0.622 | 0.437 |
| BEATs | 0.451 | 0.361 |
| BYOL-A | 0.487 | 0.239 |
| BYOL-S | 0.391 | 0.259 |
| CED | 0.496 | **0.548** |
| Dasheng | 0.696 | 0.499 |
| data2vec | 0.565 | 0.379 |
| HuBERT | 0.602 | 0.207 |
| MSM-MAE | 0.444 | 0.437 |
| wav2vec 2.0 | 0.384 | 0.254 |
| WavLM | 0.525 | 0.437 |
| Whisper | 0.646 | 0.301 |
| **JASPER** | **0.702** | 0.476 |

### XARES-LLM Track A: classification with an audio LLM

SC: Speech Commands, LC: LibriCount, VL33: VoxLingua33, VC1: VoxCeleb1, ASV: ASV15, FSC: Fluent Speech
Commands, VS: VocalSound, CR: CREMA-D, ESC: ESC-50, F50k: FSD50K (mAP), US8k: UrbanSound8K, F18: FSD18 (mAP),
GTZ: GTZAN, NS: NSynth, FMA: Free Music Archive.

| Model | Params | Hours | SC | LC | VL33 | VC1 | ASV | FSC | VS | CR | ESC | F50k | US8k | F18 | GTZ | NS | FMA | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HuBERT | 94.7M | 1k | 0.65 | 0.41 | 0.72 | 0.72 | 0.90 | **0.99** | 0.88 | 0.54 | 0.39 | 0.05 | 0.54 | 0.32 | 0.69 | 0.57 | 0.52 | 0.59 |
| WavLM | 94.7M | 60k | 0.67 | 0.31 | 0.74 | 0.68 | 0.90 | **0.99** | 0.86 | 0.57 | 0.34 | 0.04 | 0.48 | 0.25 | 0.62 | 0.52 | 0.46 | 0.56 |
| Whisper | 74.0M | 680k | **0.69** | 0.41 | **0.83** | 0.76 | 0.94 | 0.82 | 0.87 | 0.52 | 0.63 | **0.09** | 0.74 | **0.55** | 0.70 | 0.64 | **0.58** | 0.65 |
| Dasheng | 86.4M | 272k | 0.65 | 0.39 | 0.31 | **0.97** | 0.94 | 0.98 | 0.85 | **0.62** | **0.75** | 0.06 | **0.83** | 0.41 | 0.32 | **0.67** | 0.43 | 0.61 |
| wav2vec 2.0 | 94.4M | 1k | 0.15 | **0.47** | 0.23 | 0.60 | 0.81 | 0.33 | 0.86 | 0.42 | 0.32 | 0.04 | 0.43 | 0.25 | 0.65 | 0.48 | 0.47 | 0.43 |
| ULTRAS | 85.6M | 2k | 0.52 | 0.46 | 0.28 | 0.84 | **0.95** | 0.86 | **0.91** | 0.52 | 0.60 | 0.08 | 0.79 | 0.50 | 0.78 | 0.62 | 0.56 | 0.62 |
| **JASPER** | 94.4M | 2k | **0.69** | 0.45 | 0.79 | 0.74 | **0.95** | **0.99** | 0.90 | 0.55 | 0.56 | 0.07 | 0.76 | 0.43 | **0.80** | 0.63 | 0.57 | **0.66** |

Same pre-training data (Track A average): JASPER 0.58 vs. HuBERT 0.54 at 200 h, and 0.66 vs. 0.63 at 2000 h.

<details>
<summary>Track A per task, 200 h and 2000 h setups</summary>

| Setup | Model | SC | LC | VL33 | VC1 | ASV | FSC | VS | CR | ESC | F50k | US8k | F18 | GTZ | NS | FMA | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 200 h | HuBERT | 0.43 | 0.44 | 0.21 | 0.68 | 0.89 | 0.63 | 0.87 | 0.50 | 0.52 | 0.05 | 0.65 | 0.38 | 0.75 | 0.61 | 0.52 | 0.54 |
| 200 h | JASPER | 0.43 | 0.45 | 0.26 | 0.85 | 0.96 | 0.72 | 0.88 | 0.52 | 0.53 | 0.06 | 0.72 | 0.42 | 0.70 | 0.64 | 0.55 | 0.58 |
| 2000 h | HuBERT | 0.70 | 0.43 | 0.78 | 0.51 | 0.96 | 0.99 | 0.89 | 0.52 | 0.51 | 0.07 | 0.72 | 0.39 | 0.82 | 0.63 | 0.59 | 0.63 |
| 2000 h | JASPER | 0.69 | 0.45 | 0.79 | 0.74 | 0.95 | 0.99 | 0.90 | 0.55 | 0.56 | 0.07 | 0.76 | 0.43 | 0.80 | 0.63 | 0.57 | 0.66 |

</details>

### XARES-LLM Track B: generation with an audio LLM

iWER = 1 − WER (higher is better); FENSE and DATE are caption-quality scores.

| Model | Params | Hours | AISHELL-1 (iWER) | Clotho (FENSE) | LibriSpeech (iWER) | MECAT (DATE) | Song-Describer (FENSE) | Avg |
|---|---|---|---|---|---|---|---|---|
| HuBERT | 94.7M | 1k | 0.14 | 0.27 | 0.78 | 0.58 | 0.42 | 0.44 |
| WavLM | 94.7M | 60k | 0.19 | 0.21 | **0.84** | 0.58 | 0.45 | 0.45 |
| Whisper | 74.0M | 680k | **0.36** | **0.36** | 0.38 | **0.62** | 0.45 | 0.40 |
| Dasheng | 86.4M | 272k | 0.02 | 0.21 | 0.10 | 0.60 | 0.41 | 0.27 |
| wav2vec 2.0 | 94.4M | 1k | 0.00 | 0.26 | 0.00 | 0.54 | 0.43 | 0.25 |
| **JASPER** | 94.4M | 2k | 0.27 | 0.35 | 0.81 | 0.61 | **0.46** | **0.50** |

### Additional evaluation (8 tasks, accuracy %)

A later re-evaluation of the same 2000 h JASPER encoder with layer-weighted, time-averaged embeddings and an MLP
classifier, on a common set of folds and splits.

| Model | ESC-50 | IEMOCAP | LibriCount | CREMA-D | US8k | GTZAN | SPCV2 | FMA-small | Avg |
|---|---|---|---|---|---|---|---|---|---|
| JASPER | 88.70 | 68.50 | 71.84 | 77.16 | 82.72 | 91.99 | 95.26 | 57.25 | 79.18 |

## Installation

```bash
git clone https://github.com/ameen-cet/jasper.git
cd jasper
pip install -r requirements.txt
```

## Pre-trained checkpoint

| Model | Pre-training data | Download |
|---|---|---|
| JASPER Base (94.4M) | 2000 h (1000 h LibriSpeech + 1000 h AudioSet) | [OneDrive](https://indianinstituteofscience-my.sharepoint.com/:f:/g/personal/ameenudeenp_iisc_ac_in/IgBfUGJAghkPRZkYTeLLC2yLARJEn9jAF5c2mdodnD1xjY0?e=PTIzH4) (`jasper_base_2000h.pt`, 389 MB) |

SHA-256 of `jasper_base_2000h.pt`: `79a0b6e3a7624304c9e3113606658933d1b2c74b6e61ba8c85068566bd095ae5`
(check with `sha256sum jasper_base_2000h.pt`).

## Usage

Extract features from a single file (any sample rate; it is converted to 16 kHz mono):

```bash
python extract_features.py --ckpt jasper_base_2000h.pt --wav audio.wav --out feats.pt            # all 12 layers
python extract_features.py --ckpt jasper_base_2000h.pt --wav audio.wav --out feats.pt --layer 12 # one layer
```

From Python:

```python
import torch
from jasper import load_jasper

model = load_jasper("jasper_base_2000h.pt", device="cuda")
wav = torch.randn(4, 1, 16000 * 8, device="cuda")   # (batch, 1, samples) at 16 kHz
layers = model.extract_features(wav)               # (12, batch, frames, 768), 50 Hz frames
clip_embedding = layers.mean(dim=2)                # (12, batch, 768) time-averaged per layer
```

The frame rate is 50 Hz (one frame per 20 ms). For clip-level tasks we use a weighted sum of the 12 layers averaged
over time; for frame-level tasks (phoneme recognition, ASR) we use the frame-level outputs.

## Citation

```bibtex
@inproceedings{george2026jasper,
  title     = {{JASPER}: Joint Audio and Speech Pre-trained Encoder Representations},
  author    = {George, Geeth and P E, Ameenudeen and Pillai, Hrishikesh H and Ganapathy, Sriram},
  booktitle = {Proceedings of the IEEE Spoken Language Technology Workshop (SLT)},
  year      = {2026},
  note      = {arXiv:2609.27260}
}
```

## Acknowledgements

The model code is inspired by and adapted from [bshall/hubert](https://github.com/bshall/hubert), a PyTorch
implementation of HuBERT. We thank its author for making it available.
