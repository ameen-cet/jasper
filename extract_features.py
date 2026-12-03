"""Extract frozen JASPER features from an audio file (resampled to 16 kHz mono).
Saves the 12 layer outputs (12, T', 768) at 50 Hz, or one layer with --layer.
Usage: python extract_features.py --ckpt jasper.pt --wav audio.wav --out feats.pt"""

import argparse

import torch
import torchaudio

from jasper import load_jasper


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--wav", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--layer", type=int, default=None, help="1-12; default saves all layers")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model = load_jasper(args.ckpt, args.device)
    wav, sr = torchaudio.load(args.wav)
    wav = wav.mean(dim=0, keepdim=True)
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)

    feats = model.extract_features(wav.unsqueeze(0).to(args.device))[:, 0]
    if args.layer is not None:
        feats = feats[args.layer - 1]
    torch.save(feats.cpu(), args.out)
    print(f"saved {tuple(feats.shape)} to {args.out}")


if __name__ == "__main__":
    main()
