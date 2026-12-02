"""Deepfake voice detector — Streamlit prototype (FYP research objective 4).

Run from the project folder (so .streamlit/config.toml with the fixed light theme is used):
    streamlit run app/streamlit_app.py

The analysis uses exactly the same code as the notebooks (src/audio_utils.py, src/cnn.py, src/augment.py), so a clip
analysed here gets the same score as in notebooks 06 and 07:

    audio -> 16 kHz mono -> [optional phone-call simulation] -> trim silence -> peak-normalise -> first 3 s
          -> log-mel 80 x 301 -> CNN -> score (higher = more likely fake) -> compare with the model's dev threshold

Layout: one screen (no page scrolling on laptop/desktop screens). Technical details open in pop-up windows.
"""
import io
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import librosa  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from src import augment as A  # noqa: E402
from src import cnn  # noqa: E402
from src import config  # noqa: E402
from src.audio_utils import load_audio, preprocess, trim_silence  # noqa: E402
from src.evaluate import compute_eer  # noqa: E402

# ------------------------------------------------------------------ settings
MODELS = {
    "tel": {"name": "Phone-call model (recommended)", "short": "Phone-call model",
            "tech": "telephony-augmented CNN, notebook 06",
            "path": config.MODELS_DIR / "cnn_telephony" / "best.pt", "score_col": "cnn_telephony_score"},
    "clean": {"name": "Basic model", "short": "Basic model",
              "tech": "clean-trained CNN, notebook 04",
              "path": config.MODELS_DIR / "cnn" / "best.pt", "score_col": "cnn_clean_score"},
}
PHONE_LABELS = {   # plain-language names for the phone-call simulations in src/augment.py
    "clean": "No change (use the recording as it is)",
    "narrowband": "Old phone line",
    "g711": "Landline or internet call",
    "gsm": "2G mobile call",
    "amr": "Mobile call",
    "amr_noise": "Mobile call with background noise",
}
MAX_SECONDS = 120            # longer recordings: only the first 2 minutes are analysed
SEG_HOP_S = 1.5              # step between the 3-s pieces of the "whole recording" view
SEG_MIN_SPEECH_S = 1.0       # pieces with less speech than this are skipped (mostly silence)
SHORT_SPEECH_S = 1.5         # warn when the recording has less speech than this
UPLOAD_TYPES = ["wav", "flac", "mp3", "ogg", "m4a"]
REAL_COLOR, FAKE_COLOR, CLIP_COLOR, MARK_COLOR = "#2E7D32", "#C62828", "#1F3A5F", "#F57C00"
SR = config.SAMPLE_RATE
CLIP_S = config.CLIP_SECONDS

st.set_page_config(page_title="Deepfake Voice Detector", page_icon="🎙️", layout="wide",
                   initial_sidebar_state="collapsed")

# one-screen layout: compact spacing, no header bar; page scrolling switched off on screens large enough to fit it
st.markdown("""
<style>
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], footer {display: none !important;}
.block-container {padding-top: 1.1rem !important; padding-bottom: 0 !important; max-width: 1250px;}
h1 {padding: 0 !important; margin: 0 !important; font-size: 1.9rem !important;}
@media (min-width: 900px) and (min-height: 600px) {
  html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], section.main {
    overflow: hidden !important;}
}
.sub {color: #5A6573; font-size: 0.95rem; margin: 0.1rem 0 0.6rem 0;}
.step {font-weight: 700; font-size: 1.05rem; margin: 0.2rem 0 0.3rem 0; color: #1F3A5F;}
.card {border-radius: 14px; padding: 1.0rem 1.2rem; margin-bottom: 0.6rem;}
.card.fake {background: #FDECEC; border: 2px solid #C62828;}
.card.real {background: #E9F5EA; border: 2px solid #2E7D32;}
.card.empty {background: #F2F5F9; border: 2px dashed #B8C2CE; color: #5A6573;}
.verdict {font-size: 1.55rem; font-weight: 800; line-height: 1.25;}
.fake .verdict {color: #B71C1C;}
.real .verdict {color: #1B5E20;}
.conf {margin-top: 0.45rem; font-size: 1.0rem;}
.dots span {display: inline-block; width: 26px; height: 9px; border-radius: 5px; margin-right: 4px;
            background: #D5DBE3; vertical-align: middle;}
.fake .dots span.on {background: #C62828;}
.real .dots span.on {background: #2E7D32;}
.why {font-size: 0.92rem; color: #333; margin-top: 0.35rem;}
.note {font-size: 0.86rem; color: #5A6573; margin: 0.2rem 0;}
.answer {font-size: 0.95rem; margin: 0.1rem 0 0.4rem 0;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ cached resources
@st.cache_resource(show_spinner="Loading the detector…")
def load_models():
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    out = {}
    for key, m in MODELS.items():
        if m["path"].exists():
            model, ckpt = cnn.load_checkpoint(m["path"], device="cpu")
            out[key] = {"model": model, "ckpt": ckpt, "thr": float(ckpt["dev_threshold"])}
    return out


@st.cache_resource
def ffmpeg_ok() -> bool:
    if shutil.which("ffmpeg") is None:
        return False
    try:
        return not A.check_ffmpeg()["missing"]
    except Exception:  # noqa: BLE001
        return False


@st.cache_data(show_spinner=False)
def reference_scores():
    """English eval scores of both CNNs (notebook 06) -> {model key: {"real": array, "fake": array}}."""
    p = config.METRICS_DIR / "06_eval_scores.csv"
    if not p.exists():
        return {}
    df = pd.read_csv(p)
    return {k: {"real": np.sort(df.loc[df["target"] == 0, m["score_col"]].to_numpy(float)),
                "fake": np.sort(df.loc[df["target"] == 1, m["score_col"]].to_numpy(float))}
            for k, m in MODELS.items() if m["score_col"] in df}


@st.cache_data(show_spinner=False)
def test_results():
    """Error rate (EER %) of each model on the three test sets, computed from the saved notebook scores."""
    res = {k: {} for k in MODELS}
    p6, p6s, p7 = (config.METRICS_DIR / f for f in ["06_eval_scores.csv", "06_eval_subset_scores.csv",
                                                     "07_malay_scores.csv"])
    if p6.exists():
        df = pd.read_csv(p6)
        for k, m in MODELS.items():
            res[k]["english"] = compute_eer(df["target"], df[m["score_col"]])[0] * 100
    if p6s.exists():
        df = pd.read_csv(p6s)
        phone = df[df["condition"] != "clean"]
        for k, m in MODELS.items():
            res[k]["phone"] = float(np.mean([compute_eer(g["target"], g[m["score_col"]])[0] * 100
                                             for _, g in phone.groupby("condition")]))
    if p7.exists():
        df = pd.read_csv(p7)
        for k, m in MODELS.items():
            res[k]["malay"] = float(np.mean([compute_eer(g["target"], g[m["score_col"]])[0] * 100
                                             for _, g in df.groupby("condition")]))
    return res


@st.cache_data(show_spinner=False)
def example_clips():
    """A few test clips the models never trained on (only available on the computer that has the data)."""
    rows = []
    p = config.PROCESSED_DIR / "malay_test_manifest.csv"
    if p.exists():
        m = pd.read_csv(p, dtype={"file_id": str})
        # fake clips: the manifest's gender is that of the paired REAL speaker; the MMS-TTS voice is always female
        for label in ["bonafide", "spoof"]:
            part = m[m["label"] == label]
            picked = part.sample(min(4, len(part)), random_state=config.RANDOM_SEED)
            for i, (_, r) in enumerate(picked.iterrows(), start=1):
                kind = f"real person ({r['gender']})" if label == "bonafide" else "AI voice (female)"
                rows.append({"title": f"Malay · {kind} · example {i}", "path": ROOT / r["path"],
                             "file_id": r["file_id"], "language": "Malay",
                             "truth": "real" if label == "bonafide" else "fake"})
    p = config.PROCESSED_DIR / "prepared_eval.csv"
    flac = config.ASVSPOOF_DIR / "LA" / "ASVspoof2019_LA_eval" / "flac"
    if p.exists():
        e = pd.read_csv(p, dtype={"file_id": str})
        e = e[e["ok"].astype(bool)]
        for label in ["bonafide", "spoof"]:
            part = e[e["label"] == label]
            picked = part.sample(min(4, len(part)), random_state=config.RANDOM_SEED)
            for i, (_, r) in enumerate(picked.iterrows(), start=1):
                kind = "real person" if label == "bonafide" else "AI voice"
                rows.append({"title": f"English · {kind} · example {i}", "path": flac / f"{r['file_id']}.flac",
                             "file_id": r["file_id"], "language": "English",
                             "truth": "real" if label == "bonafide" else "fake"})
    return [r for r in rows if Path(r["path"]).exists()]


# ------------------------------------------------------------------ audio + analysis
def decode_upload(data: bytes, filename: str) -> np.ndarray:
    """Any supported audio file -> mono float32 at 16 kHz (same decoder as the notebooks when possible)."""
    try:
        y, _ = librosa.load(io.BytesIO(data), sr=SR, mono=True)
        return y.astype(np.float32)
    except Exception:  # noqa: BLE001  (e.g. m4a: not readable by soundfile -> decode with FFmpeg)
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("this file type needs FFmpeg, which was not found. Convert it to WAV and try again.")
        suffix = Path(filename).suffix or ".audio"
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / f"input{suffix}"
            src.write_bytes(data)
            res = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(src),
                                  "-f", "f32le", "-ac", "1", "-ar", str(SR), "pipe:1"], capture_output=True)
        if res.returncode != 0:
            raise RuntimeError("the file could not be read as audio.")
        return np.frombuffer(res.stdout, dtype=np.float32).copy()


def mel_of(y_processed: np.ndarray) -> np.ndarray:
    # float16, exactly like the log-mel caches the scores in notebooks 06/07 were computed from
    return cnn.logmel_from_audio(y_processed).astype(np.float16)


def score_mels(key: str, mels: np.ndarray) -> np.ndarray:
    m = load_models()[key]
    return cnn.predict_scores(m["model"], mels, m["ckpt"]["mel_mean"], m["ckpt"]["mel_std"], device="cpu")


@st.cache_data(show_spinner=False, max_entries=16)
def analyse(y_raw: np.ndarray, cond: str, noise_seed: int) -> dict:
    """Full analysis for every available model (cached, so opening a pop-up does not run it again)."""
    keys = list(load_models())
    y_in = A.apply_condition(y_raw, cond, noise_seed)
    y_proc, info = preprocess(y_in)
    mel = mel_of(y_proc)
    scores = {k: float(score_mels(k, mel[None])[0]) for k in keys}

    # whole-recording view: 3-s pieces of the speech (extra view; the test results use the first 3 s only)
    speech, _, _ = trim_silence(y_in)
    n, hop = config.CLIP_SAMPLES, int(SEG_HOP_S * SR)
    seg = None
    if len(speech) >= 2 * n:
        seg_rows, seg_mels = [], []
        for s0 in range(0, len(speech) - n + 1, hop):
            w, w_info = preprocess(speech[s0:s0 + n])
            used = w_info["dur_trimmed_s"] >= SEG_MIN_SPEECH_S
            seg_rows.append({"start (s)": s0 / SR, "used": used})
            if used:
                seg_mels.append(mel_of(w))
        if seg_mels:
            seg = pd.DataFrame(seg_rows)
            mels = np.stack(seg_mels)
            for k in keys:
                seg.loc[seg["used"], k] = score_mels(k, mels)
    return {"y_proc": y_proc, "info": info, "mel": mel, "scores": scores, "seg": seg}


def evidence(key: str, score: float, thr: float):
    """Share of English test voices of the OPPOSITE kind that scored beyond this score.
    AI verdict: share of REAL voices that scored this high or higher (they would be false alarms).
    Real verdict: share of AI voices that scored this low or lower (they would be missed)."""
    ref = reference_scores()
    if key not in ref:
        return None
    if score >= thr:
        r = ref[key]["real"]
        return float((len(r) - np.searchsorted(r, score, side="left")) / len(r))
    f = ref[key]["fake"]
    return float(np.searchsorted(f, score, side="right") / len(f))


def level(share):
    if share is None:
        return None, 0
    if share < 0.01:
        return "High", 3
    if share < 0.10:
        return "Medium", 2
    return "Low", 1


def pct(x: float) -> str:
    return "less than 0.1%" if x < 0.001 else f"{x:.1%}"


# ------------------------------------------------------------------ figures (pop-up windows)
def show(fig, px: int = 720):
    # fixed pixel width so the pop-up windows fit on a laptop screen without scrolling
    st.pyplot(fig, width=px)
    plt.close(fig)


def fig_score(key, score, thr):
    ref = reference_scores()
    fig, ax = plt.subplots(figsize=(8, 2.8))
    if key in ref:
        r, f = ref[key]["real"], ref[key]["fake"]
        lo = min(np.percentile(r, 0.5), np.percentile(f, 0.5), score) - 2
        hi = max(np.percentile(r, 99.5), np.percentile(f, 99.5), score) + 2
        bins = np.linspace(lo, hi, 70)
        ax.hist(np.clip(r, lo, hi), bins=bins, density=True, alpha=0.45, color=REAL_COLOR,
                label="real voices in our English tests")
        ax.hist(np.clip(f, lo, hi), bins=bins, density=True, alpha=0.45, color=FAKE_COLOR,
                label="AI voices in our English tests")
        ax.set_xlim(lo, hi)
    ax.axvline(thr, color="black", ls="--", lw=1.2, label=f"cut-off ({thr:.2f})")
    ax.axvline(score, color=MARK_COLOR, lw=3, label=f"this recording ({score:.2f})")
    ax.set_xlabel("detector score  (higher = sounds more like an AI voice)")
    ax.set_yticks([])
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    fig.tight_layout()
    return fig


def fig_input(y_proc: np.ndarray, mel: np.ndarray):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 3.3), gridspec_kw={"height_ratios": [1, 2]})
    a1.plot(np.arange(len(y_proc)) / SR, y_proc, color=CLIP_COLOR, lw=0.4)
    a1.set_xlim(0, CLIP_S)
    a1.set_ylim(-1, 1)
    a1.set_yticks([])
    a1.set_xticklabels([])
    a1.set_title("sound wave (3 s)", fontsize=9, loc="left")
    a2.imshow(mel.astype(np.float32), origin="lower", aspect="auto", cmap="magma",
              extent=[0, CLIP_S, 0, config.N_MELS])
    a2.set_title("spectrogram — what the detector looks at (log-mel, 80 × 301)", fontsize=9, loc="left")
    a2.set_xlabel("time (s)")
    a2.set_ylabel("frequency band")
    fig.tight_layout()
    return fig


def fig_segments(seg: pd.DataFrame, key: str, thr: float):
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ok = seg[seg["used"]]
    x = ok["start (s)"] + CLIP_S / 2
    ax.axhline(thr, color="black", ls="--", lw=1.2, label="cut-off")
    ax.plot(x, ok[key], color=CLIP_COLOR, lw=1.2, marker="o", ms=3.5)
    above = ok[key] >= thr
    ax.scatter(x[above], ok.loc[above, key], color=FAKE_COLOR, s=24, zorder=3, label="sounds like an AI voice")
    ax.set_xlabel("time in the recording, after the silence at the start (s)")
    ax.set_ylabel("score")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8.5, frameon=False)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ pop-up windows
@st.dialog("How does it work?", width="large")
def how_dialog():
    st.markdown("""
**What it does** — it listens to a voice recording and estimates whether the voice is a **real person** or an
**AI-generated (fake) voice**, like the cloned voices used in scam calls.

**How**
1. The first 3 seconds of speech are taken (silence at the start and end is removed, and the volume is evened out).
2. The sound is turned into a picture of its frequencies over time (a *spectrogram*).
3. A small neural network (a CNN) trained on thousands of real and AI voices gives the recording a **score**.
   A high score means it sounds like an AI voice.
4. If the score is above a fixed **cut-off**, the app says *AI voice*; otherwise *real person*.
5. **Confidence** shows how often voices of the other kind scored like this one in our tests.

**Good to know**
- The detectors learned from **English** recordings. On **Malay** voices they are still unreliable, so use the result
  as a hint only.
- No detector is perfect. In our English tests the phone-call model was wrong about 1 time in 5.
- **Never rely on this alone.** If a caller asks for money or personal details, hang up and call back on a number you
  already know (for example the number on your bank card).

<span style="color:#5A6573;font-size:0.85rem">Final Year Project prototype · Robust Deepfake Voice Detection for
Malaysian Scam Calls · Universiti Malaya. Trained on ASVspoof 2019 LA; tested on unseen English attacks, simulated
phone calls and Malay speech (Google FLEURS vs Meta MMS-TTS).</span>
""", unsafe_allow_html=True)


@st.dialog("Details", width="large")
def details_dialog(res: dict, key: str, cond: str, label: str, file_id):
    models_ = load_models()
    keys_ = list(models_)
    score, thr = res["scores"][key], models_[key]["thr"]
    info = res["info"]
    t1, t2, t3, t4 = st.tabs(["Score", "What the detector heard", "Whole recording", "Test results"])
    with t1:
        show(fig_score(key, score, thr))
        st.caption(f"{MODELS[key]['short']} ({MODELS[key]['tech']}): score {score:.2f}, cut-off {thr:.2f} "
                   "(fixed on the ASVspoof development set at its equal error rate point). The coloured areas show "
                   "the scores of 71,237 English test recordings the model never trained on.")
        if len(keys_) > 1:
            st.caption(" · ".join(f"{MODELS[k]['short']}: score {res['scores'][k]:.2f} "
                                  f"(cut-off {models_[k]['thr']:.2f})" for k in keys_))
    with t2:
        c1, c2 = st.columns([1.5, 1])
        with c1:
            show(fig_input(res["y_proc"], res["mel"]), px=620)
        with c2:
            st.audio(res["y_proc"], sample_rate=SR)
            action = {"pad": "repeated to fill 3 s", "crop": "first 3 s used", "exact": "exactly 3 s"}.get(
                info["length_action"], info["length_action"])
            rows = [("Recording", label), ("Length", f"{info['dur_raw_s']:.2f} s"),
                    ("Silence removed (start / end)", f"{info['lead_sil_s']:.2f} s / {info['trail_sil_s']:.2f} s"),
                    ("Speech", f"{info['dur_trimmed_s']:.2f} s ({action})"),
                    ("Phone-call effect", PHONE_LABELS[cond])]
            if file_id:
                rows.append(("Test file", file_id))
            st.markdown("| | |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in rows))
    with t3:
        seg = res["seg"]
        if seg is None:
            st.info("The recording has less than 6 seconds of speech, so there is nothing more to show here.")
        else:
            ok = seg[seg["used"]]
            n_ai = int((ok[key] >= thr).sum())
            show(fig_segments(seg, key, thr))
            st.caption(f"The recording was cut into 3-second pieces (every {SEG_HOP_S:g} s): **{n_ai} of {len(ok)}** "
                       "pieces sound like an AI voice"
                       + (f"; {int((~seg['used']).sum())} mostly silent pieces were skipped." if (~seg["used"]).any()
                          else ".")
                       + " The main result uses the first 3 s of speech, which is how the detectors were tested; "
                         "this view was not tested separately.")
    with t4:
        r = test_results()
        if not any(r.values()):
            st.info("The saved test results (results/metrics) were not found.")
        else:
            def f(v):
                return "—" if v is None else f"{v:.1f}%"
            lines = ["| Test set | " + " | ".join(MODELS[k]["short"] for k in keys_) + " |",
                     "|---|" + "---:|" * len(keys_)]
            for name, item in [("English recordings (unseen AI voices)", "english"),
                               ("English, simulated phone calls (5 types)", "phone"),
                               ("Malay recordings (6 conditions)", "malay")]:
                lines.append(f"| {name} | " + " | ".join(f(r[k].get(item)) for k in keys_) + " |")
            st.markdown("\n".join(lines))
            st.caption("Error rate (equal error rate, EER): how often the detector is wrong when missed AI voices and "
                       "false alarms are balanced. Lower is better; 50% is no better than guessing. English = ASVspoof "
                       "2019 LA eval; Malay = Google FLEURS (real) vs Meta MMS-TTS (AI).")


# ------------------------------------------------------------------ page
models = load_models()
if not models:
    st.error("The detector files were not found. Expected models/cnn_telephony/best.pt (notebook 06) and/or "
             "models/cnn/best.pt (notebook 04) in the project folder.")
    st.stop()
keys = list(models)
has_ffmpeg = ffmpeg_ok()

h1, h2 = st.columns([4, 1], vertical_alignment="center")
with h1:
    st.markdown("<h1>🎙️ Deepfake Voice Detector</h1>", unsafe_allow_html=True)
with h2:
    if st.button("How does it work?", width="stretch"):
        how_dialog()
st.markdown("<div class='sub'>Check whether a voice in a recording is a <b>real person</b> or an "
            "<b>AI-generated (fake) voice</b>.</div>", unsafe_allow_html=True)

left, right = st.columns([1, 1.15], gap="large")

# ---------------- left: input
with left:
    st.markdown("<div class='step'>1. Add a voice recording</div>", unsafe_allow_html=True)
    examples = example_clips()
    sources = ["Upload a file"] + (["Record my voice"] if hasattr(st, "audio_input") else []) \
        + (["Try an example"] if examples else [])
    source = st.radio("Source", sources, horizontal=True, label_visibility="collapsed")

    y_raw, label, truth, file_id, language = None, None, None, None, None
    noise_seed = config.RANDOM_SEED      # examples use the same per-clip seed as notebooks 05-07
    read_error = None
    try:
        if source == "Upload a file":
            up = st.file_uploader("Voice recording", type=UPLOAD_TYPES, label_visibility="collapsed",
                                  help="WAV, FLAC, MP3, OGG or M4A. At least 3 seconds of speech works best.")
            if up is not None:
                y_raw, label = decode_upload(up.getvalue(), up.name), up.name
        elif source == "Record my voice":
            rec = st.audio_input("Press the microphone and speak for at least 3 seconds")
            if rec is not None:
                y_raw, label = decode_upload(rec.getvalue(), "recording.wav"), "microphone recording"
        else:
            ex = st.selectbox("Example recording (not used to train the detector)", examples,
                              format_func=lambda r: r["title"])
            y_raw, label, truth = load_audio(ex["path"]), ex["title"], ex["truth"]
            file_id, language = ex["file_id"], ex["language"]
            noise_seed = A.clip_seed(ex["file_id"])
    except Exception as e:  # noqa: BLE001
        read_error = f"Sorry, this recording could not be opened: {e}"
        y_raw = None

    cut = False
    if y_raw is not None:
        cut = len(y_raw) > MAX_SECONDS * SR
        y_raw = y_raw[: MAX_SECONDS * SR]
        if source != "Record my voice":      # the recorder already has its own player
            st.audio(y_raw, sample_rate=SR)

    with st.popover("⚙️ Options", width="stretch"):
        key = st.radio("Detector", keys, format_func=lambda k: MODELS[k]["name"],
                       help="The phone-call model also learned from phone-quality audio, so it is the better choice "
                            "for call recordings. The basic model only learned from clear recordings.")
        compare = len(keys) > 1 and st.toggle("Also show the other detector's answer", value=False)
        cond = st.selectbox("Make the recording sound like a phone call", list(PHONE_LABELS),
                            format_func=lambda c: PHONE_LABELS[c], disabled=not has_ffmpeg,
                            help="For testing: passes the recording through a simulated phone line before checking it "
                                 "(narrowband 8 kHz, G.711, GSM-FR, AMR-NB, AMR-NB + noise at 10 dB). Keep 'No change' "
                                 "for recordings that already came from a phone call.")
        if not has_ffmpeg:
            cond = "clean"
            st.caption("Phone-call effects need FFmpeg, which was not found on this computer.")
    if cond != "clean" or key != keys[0]:
        st.markdown(f"<div class='note'>Using: {MODELS[key]['short']}"
                    + (f" · phone-call effect: {PHONE_LABELS[cond].lower()}" if cond != "clean" else "")
                    + "</div>", unsafe_allow_html=True)

# ---------------- right: result
with right:
    st.markdown("<div class='step'>2. Result</div>", unsafe_allow_html=True)

    if read_error:
        st.error(read_error)
    elif y_raw is None:
        st.markdown("<div class='card empty'><div class='verdict' style='color:#5A6573'>Your result will appear "
                    "here</div><div class='why'>Upload a recording, record your voice, or try an example on the "
                    "left. The check takes a few seconds.</div></div>", unsafe_allow_html=True)
    elif len(y_raw) == 0 or float(np.max(np.abs(y_raw))) < 1e-4:
        st.error("This recording is empty or silent. Please try another one.")
    else:
        try:
            with st.spinner("Checking the voice…"):
                res = analyse(y_raw, cond, noise_seed)
        except Exception as e:  # noqa: BLE001
            res = None
            st.error(f"Sorry, the check failed: {e}")
        if res is not None:
            score, thr = res["scores"][key], models[key]["thr"]
            is_ai = score >= thr
            share = evidence(key, score, thr)
            conf, n_on = level(share)
            cls = "fake" if is_ai else "real"
            verdict = "⚠️ Likely an AI-generated (fake) voice" if is_ai else "✅ Likely a real person"
            dots = "".join(f"<span class='{'on' if i < n_on else ''}'></span>" for i in range(3))
            conf_html = (f"<div class='conf'><span class='dots'>{dots}</span> <b>{conf} confidence</b></div>"
                         if conf else "")
            if share is None:
                why = ""
            elif is_ai:
                why = f"In our tests, only {pct(share)} of real voices scored this high."
            else:
                why = (f"In our tests, {pct(share)} of AI voices also scored this low"
                       + (", so a fake voice could still be missed." if share >= 0.01 else "."))
            st.markdown(f"<div class='card {cls}'><div class='verdict'>{verdict}</div>{conf_html}"
                        f"<div class='why'>{why}</div></div>", unsafe_allow_html=True)

            if truth is not None:
                right_ans = (truth == "fake") == is_ai
                what = "an <b>AI voice</b>" if truth == "fake" else "a <b>real person</b>"
                st.markdown(f"<div class='answer'>This example is {what} → the detector was "
                            f"<b>{'right ✓' if right_ans else 'wrong ✗'}</b></div>", unsafe_allow_html=True)
            if compare:
                other = [k for k in keys if k != key][0]
                o_ai = res["scores"][other] >= models[other]["thr"]
                st.markdown(f"<div class='answer'>{MODELS[other]['short']} says: "
                            f"<b>{'AI-generated voice' if o_ai else 'real person'}</b></div>", unsafe_allow_html=True)

            notes = []
            if res["info"]["dur_trimmed_s"] < SHORT_SPEECH_S:
                notes.append(f"Only {res['info']['dur_trimmed_s']:.1f} s of speech was found — a longer recording "
                             "gives a more reliable result.")
            if cut:
                notes.append(f"Only the first {MAX_SECONDS} s of the recording were checked.")
            if language == "Malay":
                notes.append("<b>Malay voice:</b> the detector is still unreliable on Malay (close to guessing in our "
                             "tests), so this result may be wrong.")
            else:
                notes.append("Works best on English. On Malay voices the result is only a hint.")
            notes.append("Not a final answer — if a caller asks for money or personal details, hang up and call back "
                         "on a number you trust.")
            st.markdown("".join(f"<div class='note'>• {n}</div>" for n in notes), unsafe_allow_html=True)

            if st.button("See details", width="stretch"):
                details_dialog(res, key, cond, label, file_id)
