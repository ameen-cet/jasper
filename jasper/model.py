"""JASPER: Joint Audio and Speech Pre-trained Encoder Representations.
Waveform encoder (CNN + 12-layer Transformer) with temporal and spectral prediction heads.
Model code adapted from bshall/hubert (https://github.com/bshall/hubert)."""

import copy
import random
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_mask_indices(shape: Tuple[int, int], mask_prob: float, device: torch.device) -> torch.Tensor:
    batch_size, sequence_length = shape
    mask = torch.zeros((batch_size, sequence_length), dtype=torch.bool, device=device)
    for b in range(batch_size):
        t = 0
        while t < sequence_length:
            if random.random() < mask_prob:
                span = 8 if random.random() < 0.8 else 16
                if t + span > sequence_length:
                    break
                mask[b, t:t + span] = True
                t += span
            else:
                t += 8
    return mask


class JASPER(nn.Module):
    def __init__(self, num_label_embeddings: int = 500, num_spec_units: int = 500, mask: bool = True):
        super().__init__()
        self._mask = mask
        self.num_spec_units = num_spec_units
        self.feature_extractor = FeatureExtractor()
        self.feature_projection = FeatureProjection()
        self.positional_embedding = PositionalConvEmbedding()
        self.norm = nn.LayerNorm(768)
        self.dropout = nn.Dropout(0.1)
        self.encoder = TransformerEncoder(
            nn.TransformerEncoderLayer(768, 12, 3072, activation="gelu", batch_first=True), 12
        )
        self.proj = nn.Linear(768, 256)
        self.mask_prob: float = 0.60
        self.masked_spec_embed = nn.Parameter(torch.FloatTensor(768).uniform_())
        self.label_embedding = nn.Embedding(num_label_embeddings, 256)
        self.register_buffer("idx", torch.arange(50).unsqueeze(1) + torch.arange(0, 399, 50))
        self.weights = nn.Parameter(torch.randn(8, 8))
        self.mlp_head_ast = nn.ModuleList(
            [nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, num_spec_units)) for _ in range(8)]
        )

    def mask(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        mask = None
        if self._mask:
            mask = compute_mask_indices((x.size(0), x.size(1)), self.mask_prob, x.device)
            x[mask] = self.masked_spec_embed.to(x.dtype)
        return x, mask

    def encode(self, x: torch.Tensor, layer: Optional[int] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.feature_extractor(x)
        x = self.feature_projection(x.transpose(1, 2))
        x, mask = self.mask(x)
        x = x + self.positional_embedding(x)
        x = self.dropout(self.norm(x))
        x = self.encoder(x, output_layer=layer)
        return x, mask

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.cosine_similarity(
            x.unsqueeze(2), self.label_embedding.weight.unsqueeze(0).unsqueeze(0), dim=-1
        )
        return logits / 0.1

    def logits_ast(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        group_size = 8
        block_len = (T + group_size - 1) // group_size
        needed_len = block_len * group_size
        if T < needed_len:
            x = torch.cat([x, torch.zeros(B, needed_len - T, D, device=x.device, dtype=x.dtype)], dim=1)

        idx = torch.arange(needed_len, device=x.device).reshape(block_len, group_size)
        selected_x = x[:, idx, :]
        factor = torch.softmax(self.weights, dim=1).view(1, group_size, 1, group_size, 1).to(x.device)
        weighted_x = (selected_x.unsqueeze(1) * factor).sum(dim=3)
        out = torch.stack([self.mlp_head_ast[i](weighted_x[:, i]) for i in range(group_size)], dim=1)

        target_len = 50
        if out.size(2) < target_len:
            pad = torch.zeros(B, group_size, target_len - out.size(2), self.num_spec_units,
                              device=out.device, dtype=out.dtype)
            out = torch.cat([out, pad], dim=2)
        return out[:, :, :target_len, :]

    @torch.no_grad()
    def extract_features(self, wavs: torch.Tensor) -> torch.Tensor:
        """wavs: (B, 1, T) at 16 kHz. Returns all 12 layer outputs, shape (12, B, T', 768)."""
        self.eval()
        x = self.feature_extractor(wavs)
        x = self.feature_projection(x.transpose(1, 2))
        x = x + self.positional_embedding(x)
        x = self.dropout(self.norm(x))
        hidden_states = []
        for layer in self.encoder.layers:
            x = layer(x)
            hidden_states.append(x)
        return torch.stack(hidden_states, dim=0)

    def forward(self, x: torch.Tensor):
        x, mask = self.encode(x)
        logits_ast = self.logits_ast(x)
        logits_hubert = self.logits(self.proj(x))
        return logits_hubert, logits_ast, mask


class FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv0 = nn.Conv1d(1, 512, 10, 5, bias=False)
        self.norm0 = nn.GroupNorm(512, 512)
        self.conv1 = nn.Conv1d(512, 512, 3, 2, bias=False)
        self.conv2 = nn.Conv1d(512, 512, 3, 2, bias=False)
        self.conv3 = nn.Conv1d(512, 512, 3, 2, bias=False)
        self.conv4 = nn.Conv1d(512, 512, 3, 2, bias=False)
        self.conv5 = nn.Conv1d(512, 512, 2, 2, bias=False)
        self.conv6 = nn.Conv1d(512, 512, 2, 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.norm0(self.conv0(x)))
        for conv in (self.conv1, self.conv2, self.conv3, self.conv4, self.conv5, self.conv6):
            x = F.gelu(conv(x))
        return x


class FeatureProjection(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(512)
        self.projection = nn.Linear(512, 768)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.projection(self.norm(x)))


class PositionalConvEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        conv = nn.Conv1d(768, 768, kernel_size=128, padding=128 // 2, groups=16)
        self.conv = nn.utils.parametrizations.weight_norm(conv, name="weight", dim=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x.transpose(1, 2))
        x = F.gelu(x[:, :, :-1])
        return x.transpose(1, 2)


class TransformerEncoder(nn.Module):
    def __init__(self, encoder_layer: nn.TransformerEncoderLayer, num_layers: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers

    def forward(self, src: torch.Tensor, mask: torch.Tensor = None,
                src_key_padding_mask: torch.Tensor = None, output_layer: Optional[int] = None) -> torch.Tensor:
        output = src
        for layer in self.layers[:output_layer]:
            output = layer(output, src_mask=mask, src_key_padding_mask=src_key_padding_mask)
        return output


def load_jasper(checkpoint_path: str, device: str = "cpu") -> JASPER:
    """Load a JASPER checkpoint (full training checkpoint or weights-only state dict)."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt.get("hubert", ckpt.get("model", ckpt))
    state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}
    model = JASPER(
        num_label_embeddings=state["label_embedding.weight"].shape[0],
        num_spec_units=state["mlp_head_ast.0.2.weight"].shape[0],
        mask=False,
    )
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
