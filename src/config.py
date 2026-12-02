from pathlib import Path

# ---------- PATHS ----------
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
SYNTHETIC_DIR = DATA_DIR / "synthetic_malay"

ASVSPOOF_DIR = RAW_DIR / "asvspoof2019_la"
ITW_DIR = RAW_DIR / "in_the_wild"
MALAY_DIR = RAW_DIR / "malay_form"

MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "results" / "figures"
METRICS_DIR = ROOT / "results" / "metrics"

# ---------- AUDIO SETTINGS ----------
SAMPLE_RATE = 16000        # all audio resampled to 16 kHz
PHONE_SAMPLE_RATE = 8000   # telephony simulation
CLIP_SECONDS = 3.0         # fixed clip length
CLIP_SAMPLES = int(SAMPLE_RATE * CLIP_SECONDS)

# ---------- FEATURE SETTINGS ----------
N_MFCC = 40
N_MELS = 80
N_FFT = 512
HOP_LENGTH = 160           # 10 ms at 16 kHz
WIN_LENGTH = 400           # 25 ms at 16 kHz

# ---------- REPRODUCIBILITY ----------
RANDOM_SEED = 42

# make sure output folders exist
for d in [INTERIM_DIR, PROCESSED_DIR, SYNTHETIC_DIR, MODELS_DIR, FIGURES_DIR, METRICS_DIR]:
    d.mkdir(parents=True, exist_ok=True)