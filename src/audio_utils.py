"""Audio loading and preprocessing.

The same functions are used for ASVspoof, the Malay recordings and the Streamlit app,
so every audio clip goes through exactly the same pipeline:

    load (16 kHz mono) -> trim leading/trailing silence -> peak-normalise -> fixed length (repeat-pad / crop)
"""
import librosa
import numpy as np

from src import config

TOP_DB = 30          # quieter than (peak - 30 dB) at the edges counts as silence
MIN_KEEP_S = 0.5     # if trimming would leave less than this, keep the untrimmed audio
PEAK_TARGET = 0.95   # peak amplitude after normalisation


def load_audio(path, sr: int = config.SAMPLE_RATE) -> np.ndarray:
    """Load any audio file as mono float32 at `sr` Hz."""
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    return y.astype(np.float32)


def trim_silence(y: np.ndarray, sr: int = config.SAMPLE_RATE, top_db: float = TOP_DB,
                 min_keep_s: float = MIN_KEEP_S):
    """Remove leading/trailing silence.

    Returns (trimmed audio, samples removed at start, samples removed at end).
    """
    if len(y) == 0:
        return y, 0, 0
    _, (start, end) = librosa.effects.trim(y, top_db=top_db)
    if (end - start) < int(min_keep_s * sr):
        return y, 0, 0
    return y[start:end], int(start), int(len(y) - end)


def peak_normalize(y: np.ndarray, target: float = PEAK_TARGET) -> np.ndarray:
    """Scale so the loudest sample equals `target` (removes loudness differences)."""
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak < 1e-6:
        return y.astype(np.float32)
    return (y * (target / peak)).astype(np.float32)


def fix_length(y: np.ndarray, n: int = config.CLIP_SAMPLES):
    """Make the clip exactly `n` samples.

    Longer clips keep the first `n` samples; shorter clips are repeated (tiled) instead of
    zero-padded, so no artificial silence is added back.
    Returns (audio, action) where action is "crop", "pad" or "exact".
    """
    if len(y) == n:
        return y.astype(np.float32), "exact"
    if len(y) > n:
        return y[:n].astype(np.float32), "crop"
    if len(y) == 0:
        return np.zeros(n, dtype=np.float32), "pad"
    reps = int(np.ceil(n / len(y)))
    return np.tile(y, reps)[:n].astype(np.float32), "pad"


def preprocess(y: np.ndarray, sr: int = config.SAMPLE_RATE, trim: bool = True,
               normalize: bool = True, fixed_length: bool = True):
    """Full pipeline. Returns (processed audio, info dict)."""
    info = {"dur_raw_s": len(y) / sr}
    lead = trail = 0
    if trim:
        y, lead, trail = trim_silence(y, sr)
    info["lead_sil_s"] = lead / sr
    info["trail_sil_s"] = trail / sr
    info["dur_trimmed_s"] = len(y) / sr
    if normalize:
        y = peak_normalize(y)
    action = "none"
    if fixed_length:
        y, action = fix_length(y)
    info["length_action"] = action
    return y, info
