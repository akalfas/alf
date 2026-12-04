"""Single source of truth for Alf Romanian KWS classes, DSP constants, and paths."""

from __future__ import annotations

from pathlib import Path

# Repository paths
KWS_DIR = Path(__file__).resolve().parent
REPO_ROOT = KWS_DIR.parent.parent
DATA_DIR = KWS_DIR / "data"
REAL_DATA_DIR = DATA_DIR / "real"
SYNTHETIC_DATA_DIR = DATA_DIR / "synthetic"
CHECKPOINTS_DIR = KWS_DIR / "checkpoints"

WEB_DIR = REPO_ROOT / "web"
WEB_MODELS_DIR = WEB_DIR / "public" / "models"
WEB_FIXTURES_DIR = WEB_DIR / "tests" / "fixtures"

ONNX_FILENAME = "alf_kws_4cmd.onnx"
FILTERBANK_FILENAME = "mel_filterbank.json"
PARITY_FIXTURE_FILENAME = "parity_fixture.json"

# Target vocabulary (7 classes total: 5 commands + unknown + noise)
CLASSES: tuple[str, ...] = (
    "sezi",
    "culcat",
    "pas",
    "stop",
    "bravo",
    "unknown",
    "noise",
)
COMMAND_CLASSES: tuple[str, ...] = ("sezi", "culcat", "pas", "stop", "bravo")
CLASS_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(CLASSES)}
IDX_TO_CLASS: dict[int, str] = {idx: name for idx, name in enumerate(CLASSES)}

# Romanian display forms (used for TTS synthesis with proper diacritics)
COMMAND_TEXT_VARIANTS: dict[str, list[str]] = {
    "sezi": ["Șezi!", "Șezi.", "Șezi", "Alf, șezi!", "Hai, șezi!"],
    "culcat": ["Culcat!", "Culcat.", "Culcat", "Alf, culcat!", "Hai, culcat!"],
    "pas": ["Pas!", "Pas.", "Pas", "La pas!", "Hai, pas!"],
    "stop": ["Stop!", "Stop.", "Stop", "stoop", "Stop, Alf!", "stop..."],
    "bravo": ["Bravo!", "Bravo.", "Braaavo!", "Bravo, băiatu!", "Bravo, Alf!"],
}

# Phonetic traps in Romanian that sound close to target commands
HARD_NEGATIVES_BY_TARGET: dict[str, list[str]] = {
    "sezi": [
        "șase",
        "șapte",
        "și",
        "ieși",
        "vezi",
        "zece",
        "ce zici",
        "șervețel",
        "așează",
        "șezlong",
        "zi",
    ],
    "culcat": [
        "curat",
        "plecat",
        "călcat",
        "urcat",
        "mâncat",
        "uitați",
        "încet",
        "cat",
        "culcă",
        "băgat",
    ],
    "pas": [
        "lasă",
        "las",
        "glas",
        "ceas",
        "nas",
        "azi",
        "stai",
        "sus",
        "jos",
        "hai",
        "pa",
        "vas",
        "masă",
    ],
    "stop": [
        "tot",
        "opt",
        "loc",
        "pot",
        "foc",
        "joc",
        "scos",
        "stau",
        "stol",
        "stoc",
        "top",
        "hop",
    ],
    "bravo": [
        "vreau",
        "vrei",
        "vă rog",
        "ba da",
        "gata",
        "foarte",
        "bine",
        "hai vino",
        "brav",
        "iară",
    ],
}

GENERAL_UNKNOWN_WORDS: list[str] = [
    "Alf",
    "aici",
    "acum",
    "așteaptă",
    "bun",
    "câine",
    "acasă",
    "afară",
    "lesa",
    "mingea",
    "apă",
    "nu",
    "da",
    "stânga",
    "dreapta",
    "ușor",
    "repede",
    "frumos",
    "cuminte",
    "mergem",
    "oprește",
    "salut",
    "ce faci",
    "unde ești",
]

# Exact DSP constants (must match web/src/voice/dsp/logMel.ts bit-for-bit)
SAMPLE_RATE: int = 16000
WINDOW_MS: int = 1000
WINDOW_SAMPLES: int = 16000  # 1000 ms @ 16 kHz (fits drawn-out ~950 ms commands without clipping onset!)
N_FFT: int = 512
N_FREQ_BINS: int = N_FFT // 2 + 1  # 257
WIN_LENGTH: int = 400  # 25 ms @ 16 kHz
HOP_LENGTH: int = 160  # 10 ms @ 16 kHz
NUM_FRAMES: int = 1 + (WINDOW_SAMPLES - WIN_LENGTH) // HOP_LENGTH  # 98 causal frames
N_MELS: int = 40
F_MIN: float = 60.0
F_MAX: float = 7600.0
MEL_EPS: float = 1e-10
NORM_STD_FLOOR: float = 0.8

# Right-aligned windowing parameters (wide 15-165 ms plateau = 4+ streaming frames)
TAIL_MARGIN_MIN_MS: float = 15.0
TAIL_MARGIN_MAX_MS: float = 165.0
TRIM_TOP_DB: float = 28.0
TRIM_COLLAR_MS: float = 25.0

# Browser runtime inference defaults
INFERENCE_STRIDE_SAMPLES: int = 560  # 35 ms @ 16 kHz
COMMAND_PROB_THRESHOLD: float = 0.85
UNKNOWN_MAX_PROB: float = 0.30
COOLDOWN_MS: int = 650
