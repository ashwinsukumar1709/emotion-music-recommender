# =============================================================================
# config.py — Emotion-Based Music Recommendation Engine
# Author: Ashwin Sukumar | B.Sc. Computer Science, SRM University (2021)
# =============================================================================
# This file stores ALL project settings in one place.
# Changing a value here automatically updates it everywhere in the project.
# This is a standard software engineering practice called "single source of truth".
# =============================================================================

import os

# ── Paths ─────────────────────────────────────────────────────────────────────

# Base directory: wherever this config.py file is located on your computer
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Path to the Spotify CSV dataset (downloaded from Kaggle)
DATA_PATH = os.path.join(BASE_DIR, "data", "tracks.csv")

# Where to save output plots and the trained model
RESULTS_DIR  = os.path.join(BASE_DIR, "results")
MODEL_PATH   = os.path.join(RESULTS_DIR, "knn_emotion_model.pkl")
SCALER_PATH  = os.path.join(RESULTS_DIR, "feature_scaler.pkl")

# ── Audio Features Used for Emotion Detection ─────────────────────────────────
# These are the Spotify audio features our model uses.
# Each feature is a number between 0.0 and 1.0 (except tempo and loudness).
#
# valence      : Musical "positiveness" — how happy/cheerful a song sounds
#                0.0 = very sad/dark,  1.0 = very happy/euphoric
#
# energy       : Perceptual intensity and activity of a track
#                0.0 = very calm/quiet,  1.0 = very loud/fast/noisy
#
# danceability : How suitable a track is for dancing
#                0.0 = least danceable,  1.0 = most danceable
#
# tempo        : Speed of the track in Beats Per Minute (BPM)
#                Typical range: 60 (slow ballad) → 200 (very fast EDM)
#
# acousticness : Probability that the track uses acoustic instruments
#                0.0 = electric/synthetic,  1.0 = purely acoustic
#
# speechiness  : Presence of spoken words (rap, podcast, talk)
#                > 0.66 = mostly speech,  < 0.33 = mostly music
#
# loudness     : Overall loudness in decibels (dB). Typical range: -60 to 0 dB.

FEATURE_COLUMNS = [
    "valence",
    "energy",
    "danceability",
    "tempo",
    "acousticness",
    "speechiness",
    "loudness",
]

# ── Emotion Categories ────────────────────────────────────────────────────────
# The 5 emotional states our engine can detect and match.
# These map to specific ranges of valence and energy (see emotion_mapper.py).
#
#   HAPPY     : high valence + high energy  → upbeat pop, dance music
#   SAD       : low valence  + low energy   → slow ballads, blues
#   ENERGETIC : low valence  + high energy  → rock, metal, intense EDM
#   CALM      : high valence + low energy   → acoustic, ambient, lo-fi
#   ANGRY     : very low valence + very high energy → heavy metal, hardcore
#
EMOTION_LABELS = ["happy", "sad", "energetic", "calm", "angry"]
NUM_EMOTIONS   = len(EMOTION_LABELS)  # = 5

# ── Model Hyperparameters ─────────────────────────────────────────────────────
# K in K-Nearest Neighbours: the number of "neighbours" to consult
# when classifying a new data point.
# Smaller K = more sensitive to noise
# Larger K  = smoother boundaries but may miss subtle patterns
KNN_NEIGHBOURS = 7

# Fraction of data used for testing (vs training)
# 0.2 = 20% test, 80% train
TEST_SIZE = 0.2

# Ensures the random train/test split is the same every time you run the code
RANDOM_SEED = 42

# ── Recommendation Settings ───────────────────────────────────────────────────
# How many song recommendations to show the user
TOP_N_RECOMMENDATIONS = 10

# Minimum song popularity score (0–100) to filter low-quality tracks
MIN_POPULARITY = 20

# ── Display Settings ──────────────────────────────────────────────────────────
# Colour codes used for terminal output (ANSI escape codes)
COLOUR_RESET  = "\033[0m"
COLOUR_BOLD   = "\033[1m"
COLOUR_BLUE   = "\033[94m"
COLOUR_GREEN  = "\033[92m"
COLOUR_YELLOW = "\033[93m"
COLOUR_RED    = "\033[91m"
COLOUR_CYAN   = "\033[96m"

# Emoji icons for each emotion (displayed in terminal output)
EMOTION_EMOJI = {
    "happy":     "😄",
    "sad":       "😢",
    "energetic": "⚡",
    "calm":      "😌",
    "angry":     "😠",
}

# Colour for each emotion (used in plots)
EMOTION_COLOURS = {
    "happy":     "#F59E0B",   # Amber / yellow
    "sad":       "#3B82F6",   # Blue
    "energetic": "#EF4444",   # Red
    "calm":      "#10B981",   # Green
    "angry":     "#7C3AED",   # Purple
}
