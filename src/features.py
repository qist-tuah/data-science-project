"""Feature extraction: log-mel spectrogram, MFCC and LFCC.

Frame-level features (2-D, for CNNs and plots):  frame_features(y)
Clip-level features (1-D, for classical models): clip_features(y)
    MFCC: 40 coeffs x (static, delta, delta-delta) x (mean, std) = 240 values
    LFCC: 20 coeffs x (static, delta, delta-delta) x (mean, std) = 120 values
"""
from functools import lru_cache

import librosa
import numpy as np
import scipy.fft

from src import config
from src.audio_utils import load_audio, preprocess

N_LFCC = 20
N_LFCC_FILTERS = 20
DELTA_WIDTH = 9


def power_spectrogram(y: np.ndarray) -> np.ndarray:
    return np.abs(librosa.stft(y, n_fft=config.N_FFT, hop_length=config.HOP_LENGTH,
                               win_length=config.WIN_LENGTH)) ** 2


@lru_cache(maxsize=4)
def linear_filterbank(sr: int = config.SAMPLE_RATE, n_fft: int = config.N_FFT,
                      n_filters: int = N_LFCC_FILTERS) -> np.ndarray:
    """Triangular filters spaced evenly on a LINEAR frequency scale (used for LFCC).

    Unlike the mel scale, this keeps good resolution at high frequencies,
    where many synthesis artefacts appear.
    """
    n_bins = n_fft // 2 + 1
    edges = np.linspace(0, sr / 2, n_filters + 2)
    bin_freqs = np.linspace(0, sr / 2, n_bins)
    fb = np.zeros((n_filters, n_bins), dtype=np.float64)
    for i in range(n_filters):
        left, centre, right = edges[i:i + 3]
        rising = (bin_freqs - left) / (centre - left)
        falling = (right - bin_freqs) / (right - centre)
        fb[i] = np.maximum(0.0, np.minimum(rising, falling))
    return fb


def logmel(S: np.ndarray, sr: int = config.SAMPLE_RATE) -> np.ndarray:
    mel = librosa.feature.melspectrogram(S=S, sr=sr, n_fft=config.N_FFT, n_mels=config.N_MELS)
    return librosa.power_to_db(mel, ref=1.0, top_db=80.0)


def mfcc(logmel_db: np.ndarray) -> np.ndarray:
    return librosa.feature.mfcc(S=logmel_db, n_mfcc=config.N_MFCC)


def lfcc(S: np.ndarray, sr: int = config.SAMPLE_RATE) -> np.ndarray:
    energies = linear_filterbank(sr, config.N_FFT, N_LFCC_FILTERS) @ S
    return scipy.fft.dct(np.log(energies + 1e-10), type=2, axis=0, norm="ortho")[:N_LFCC]


def add_deltas(F: np.ndarray) -> np.ndarray:
    """Stack static + delta + delta-delta coefficients."""
    n_frames = F.shape[1]
    width = min(DELTA_WIDTH, n_frames if n_frames % 2 == 1 else n_frames - 1)
    if width < 3:
        zeros = np.zeros_like(F)
        return np.vstack([F, zeros, zeros])
    return np.vstack([F, librosa.feature.delta(F, width=width, order=1),
                      librosa.feature.delta(F, width=width, order=2)])


def stats_pool(F: np.ndarray) -> np.ndarray:
    """Summarise frames into one vector: mean and standard deviation of every row."""
    return np.concatenate([F.mean(axis=1), F.std(axis=1)]).astype(np.float32)


def frame_features(y: np.ndarray, sr: int = config.SAMPLE_RATE) -> dict:
    S = power_spectrogram(y)
    lm = logmel(S, sr)
    return {"logmel": lm, "mfcc": mfcc(lm), "lfcc": lfcc(S, sr)}


def clip_features(y: np.ndarray, sr: int = config.SAMPLE_RATE) -> dict:
    f = frame_features(y, sr)
    return {"mfcc": stats_pool(add_deltas(f["mfcc"])), "lfcc": stats_pool(add_deltas(f["lfcc"]))}


def feature_names(kind: str) -> list:
    n = config.N_MFCC if kind == "mfcc" else N_LFCC
    names = []
    for stat in ["mean", "std"]:
        for order in ["static", "delta", "delta2"]:
            names += [f"{kind}{i:02d}_{order}_{stat}" for i in range(n)]
    return names


def process_file(path) -> dict:
    """Load -> preprocess -> clip-level features. Safe for parallel workers (never raises)."""
    try:
        y, info = preprocess(load_audio(path))
        feats = clip_features(y)
        return {"ok": True, "error": "", **info, **feats}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
