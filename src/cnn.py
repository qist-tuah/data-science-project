"""CNN deepfake detector on log-mel spectrograms.

Used by notebook 04 (training), later notebooks (telephony / Malay tests) and the Streamlit app.

Input : log-mel spectrogram of a preprocessed clip, shape (N_MELS, frames) = (80, 301) for 3 s
Output: one logit per clip, higher = more likely spoof (fake)
"""
import numpy as np
import torch
import torch.nn as nn

from src import config
from src import features as fx
from src.audio_utils import load_audio, preprocess

N_FRAMES = 1 + config.CLIP_SAMPLES // config.HOP_LENGTH   # 301 for 3 s at 10 ms hop


# ------------------------------------------------------------------ features
def logmel_from_audio(y: np.ndarray) -> np.ndarray:
    """Log-mel (dB) of an already preprocessed clip -> float32 (N_MELS, N_FRAMES)."""
    return fx.logmel(fx.power_spectrogram(y)).astype(np.float32)


def logmel_file(path):
    """Load -> preprocess -> log-mel as float16. Safe for parallel workers (returns None on error)."""
    try:
        y, _ = preprocess(load_audio(path))
        m = logmel_from_audio(y)
        if m.shape != (config.N_MELS, N_FRAMES):
            return None
        return m.astype(np.float16)
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------------ model
class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x):
        return self.net(x)


class LogMelCNN(nn.Module):
    """Compact 4-block CNN (~0.4 M parameters) with global average + max pooling."""

    def __init__(self, channels=(16, 32, 64, 128), dropout=0.3):
        super().__init__()
        blocks, c_in = [], 1
        for c in channels:
            blocks.append(ConvBlock(c_in, c))
            c_in = c
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(2 * c_in, 64), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(64, 1),
        )

    def forward(self, x):                      # x: (B, 1, n_mels, frames)
        h = self.features(x)
        h = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)
        return self.head(h).squeeze(1)


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ------------------------------------------------------------------ training helpers
def spec_augment(x: torch.Tensor, n_freq_masks=2, max_freq=10, n_time_masks=2, max_time=30) -> torch.Tensor:
    """SpecAugment-style masking on a normalised batch (B, 1, F, T); masked cells set to 0 (= mean)."""
    x = x.clone()
    B, _, F, T = x.shape
    for b in range(B):
        for _ in range(n_freq_masks):
            w = int(torch.randint(0, max_freq + 1, (1,)))
            f0 = int(torch.randint(0, max(1, F - w), (1,)))
            x[b, :, f0:f0 + w, :] = 0
        for _ in range(n_time_masks):
            w = int(torch.randint(0, max_time + 1, (1,)))
            t0 = int(torch.randint(0, max(1, T - w), (1,)))
            x[b, :, :, t0:t0 + w] = 0
    return x


def normalise(batch: np.ndarray, mean: np.ndarray, std: np.ndarray) -> torch.Tensor:
    """(B, F, T) float16/32 numpy -> normalised float32 tensor (B, 1, F, T)."""
    x = (batch.astype(np.float32) - mean[None, :, None]) / std[None, :, None]
    return torch.from_numpy(x).unsqueeze(1)


@torch.no_grad()
def predict_scores(model, X, mean, std, batch_size=256, device="cpu") -> np.ndarray:
    """Spoof scores (logits) for an array or memmap of log-mels (N, F, T)."""
    model.eval()
    out = np.empty(len(X), dtype=np.float32)
    for i in range(0, len(X), batch_size):
        xb = normalise(np.asarray(X[i:i + batch_size]), mean, std).to(device)
        out[i:i + batch_size] = model(xb).float().cpu().numpy()
    return out


def load_checkpoint(path, device="cpu"):
    """Load a trained CNN checkpoint saved by notebook 04. Returns (model, checkpoint dict)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = LogMelCNN(**ckpt.get("model_kwargs", {}))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt


def score_audio(model, ckpt, y_raw: np.ndarray, device="cpu") -> float:
    """Spoof score for one raw 16 kHz audio array (applies the full preprocessing)."""
    y, _ = preprocess(y_raw)
    m = logmel_from_audio(y)[None]
    return float(predict_scores(model, m, ckpt["mel_mean"], ckpt["mel_std"], device=device)[0])
