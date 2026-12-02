"""Telephony channel simulation (scam-call conditions).

A real scam call reaches the victim like this:

    caller's voice (+ background noise) -> phone network (8 kHz, 300-3400 Hz, speech codec) -> received audio

`apply_condition(y, name)` reproduces that on a 16 kHz clip and returns 16 kHz audio again, so the
received audio can go through exactly the same preprocessing and models as clean audio.

The recording's own leading/trailing silence is trimmed FIRST (same rule as notebook 02), before noise and the
phone channel are applied. Otherwise the added noise would fill the silence, trimming could no longer remove it, and
the known ASVspoof silence-length shortcut (bonafide clips have longer silences) would come back.
Codecs are run with FFmpeg (G.711 mu-law, GSM-FR, AMR-NB), the same codecs used by real phone networks.
"""
import subprocess
import zlib

import numpy as np

from src import config
from src import features as fx
from src.audio_utils import load_audio, preprocess, trim_silence

PHONE_BAND = (300, 3400)   # Hz, classic telephone band
PIPELINE = "v2: trim silence -> noise -> phone channel"   # part of every cache signature (changing it rebuilds caches)

# name -> settings. order = order used in tables and figures
CONDITIONS = {
    "clean":      {"label": "Clean (no phone channel)",     "codec": None},
    "narrowband": {"label": "Narrowband 8 kHz (no codec)",  "codec": "pcm_s16le",         "fmt": "s16le", "bitrate": None},
    "g711":       {"label": "G.711 µ-law (landline/VoIP)",  "codec": "pcm_mulaw",         "fmt": "mulaw", "bitrate": None},
    "gsm":        {"label": "GSM-FR 13 kbps (2G mobile)",   "codec": "libgsm",            "fmt": "gsm",   "bitrate": None},
    "amr":        {"label": "AMR-NB 12.2 kbps (mobile)",    "codec": "libopencore_amrnb", "fmt": "amr",   "bitrate": "12.2k"},
    "amr_noise":  {"label": "AMR-NB + noise (SNR 10 dB)",   "codec": "libopencore_amrnb", "fmt": "amr",   "bitrate": "12.2k",
                   "snr_db": 10.0},
}
REQUIRED_ENCODERS = {"pcm_mulaw", "libgsm", "libopencore_amrnb"}


# ------------------------------------------------------------------ FFmpeg helpers
def available_encoders() -> set:
    out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, check=True).stdout
    return {line.split()[1] for line in out.splitlines() if len(line.split()) > 1 and line.strip()[:1] in "AVS"}


def check_ffmpeg() -> dict:
    """Return {'version': str, 'missing': set} - raises FileNotFoundError if ffmpeg is not on PATH."""
    version = subprocess.run(["ffmpeg", "-hide_banner", "-version"], capture_output=True, text=True,
                             check=True).stdout.splitlines()[0]
    return {"version": version, "missing": REQUIRED_ENCODERS - available_encoders()}


def _ffmpeg(args, data: bytes) -> bytes:
    res = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", *args],
                         input=data, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.decode(errors="ignore").strip()[:300])
    return res.stdout


def phone_channel(y: np.ndarray, codec: str, fmt: str, bitrate=None, sr: int = config.SAMPLE_RATE) -> np.ndarray:
    """16 kHz float audio -> 300-3400 Hz band-pass -> 8 kHz -> codec -> decode -> back to 16 kHz float32."""
    raw_in = np.clip(y, -1.0, 1.0).astype(np.float32).tobytes()
    enc_args = ["-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
                "-af", f"highpass=f={PHONE_BAND[0]},lowpass=f={PHONE_BAND[1]}",
                "-ar", "8000", "-ac", "1", "-c:a", codec]
    if bitrate:
        enc_args += ["-b:a", bitrate]
    encoded = _ffmpeg(enc_args + ["-f", fmt, "pipe:1"], raw_in)
    dec_in = ["-f", fmt] + (["-ar", "8000", "-ac", "1"] if fmt in ("s16le", "mulaw") else []) + ["-i", "pipe:0"]
    decoded = _ffmpeg(dec_in + ["-f", "f32le", "-ar", str(sr), "-ac", "1", "pipe:1"], encoded)
    return np.frombuffer(decoded, dtype=np.float32).copy()


# ------------------------------------------------------------------ noise
def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Pink (1/f) noise: more energy at low frequencies, closer to real background noise than white noise."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    f[0] = f[1] if n > 1 else 1.0
    noise = np.fft.irfft(spec / np.sqrt(f), n)
    return (noise / (np.std(noise) + 1e-12)).astype(np.float32)


def add_noise(y: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    p_signal = float(np.mean(y.astype(np.float64) ** 2))
    if p_signal <= 0:
        return y
    noise = pink_noise(len(y), rng) * np.sqrt(p_signal / (10 ** (snr_db / 10)))
    return (y + noise).astype(np.float32)


def clip_seed(file_id: str) -> int:
    """Deterministic per-clip seed so the same clip always gets the same noise."""
    return (zlib.crc32(file_id.encode()) + config.RANDOM_SEED) % (2**32)


# ------------------------------------------------------------------ main entry points
def apply_condition(y: np.ndarray, name: str, seed: int = config.RANDOM_SEED) -> np.ndarray:
    """Apply one telephony condition to raw 16 kHz audio. 'clean' returns the audio unchanged."""
    c = CONDITIONS[name]
    if c["codec"] is None:
        return y
    y, _, _ = trim_silence(y)          # remove the recording's own silence before noise can hide it
    if "snr_db" in c:
        y = add_noise(y, c["snr_db"], np.random.default_rng(seed))
    return phone_channel(y, c["codec"], c["fmt"], c.get("bitrate"))


def process_condition(path, name: str, file_id: str) -> dict:
    """load -> telephony condition -> notebook-02 preprocessing -> log-mel (float16) + MFCC + LFCC.
    Safe for parallel workers (never raises)."""
    try:
        y = apply_condition(load_audio(path), name, clip_seed(file_id))
        y, _ = preprocess(y)
        S = fx.power_spectrogram(y)
        lm = fx.logmel(S)
        mf = fx.stats_pool(fx.add_deltas(fx.mfcc(lm)))
        lf = fx.stats_pool(fx.add_deltas(fx.lfcc(S)))
        return {"ok": True, "logmel": lm.astype(np.float16), "mfcc": mf, "lfcc": lf, "error": ""}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
