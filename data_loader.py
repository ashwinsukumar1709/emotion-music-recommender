# =============================================================================
# data_loader.py — Emotion-Based Music Recommendation Engine
# Author: Ashwin Sukumar
# =============================================================================
# This file handles loading, cleaning, and preparing the Spotify dataset.
#
# ABOUT THE DATASET:
#   Name    : Spotify Tracks Dataset
#   Source  : https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset
#   Size    : ~114,000 tracks across 125 genres
#   Features: 20 columns including audio analysis features computed by Spotify
#
# KEY COLUMNS WE USE:
#   track_name     : Song title
#   artists        : Artist name(s)
#   album_name     : Album title
#   track_genre    : Music genre (e.g., pop, rock, jazz)
#   popularity     : Popularity score 0–100 (based on play count)
#   valence        : Musical positiveness (0.0–1.0)
#   energy         : Intensity (0.0–1.0)
#   danceability   : Dance suitability (0.0–1.0)
#   tempo          : Speed in BPM
#   acousticness   : Acoustic instrument probability (0.0–1.0)
#   speechiness    : Presence of spoken words (0.0–1.0)
#   loudness       : Overall loudness in dB (-60 to 0)
# =============================================================================

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


def load_dataset():
    """
    Loads the Spotify CSV file into a pandas DataFrame.

    WHAT IS A DATAFRAME?
    A DataFrame is a 2D table — like an Excel spreadsheet in Python.
    Each row = one song. Each column = one feature (e.g., 'valence', 'energy').
    pandas is the most popular library for working with tabular data in Python.

    Returns:
        pd.DataFrame: The raw dataset as loaded from CSV
    """
    if not os.path.exists(config.DATA_PATH):
        raise FileNotFoundError(
            f"\n  Dataset not found at: {config.DATA_PATH}\n"
            f"  Please download it from Kaggle:\n"
            f"  https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset\n"
            f"  Then place the CSV file at: data/tracks.csv"
        )

    print(f"  Loading dataset from: {config.DATA_PATH}")
    # pd.read_csv() reads a CSV file into a DataFrame
    df = pd.read_csv(config.DATA_PATH)
    print(f"  Raw dataset shape: {df.shape[0]:,} rows × {df.shape[1]} columns")

    return df


def clean_dataset(df):
    """
    Cleans and preprocesses the raw DataFrame.

    DATA CLEANING STEPS:
    ─────────────────────
    1. Keep only the columns we actually need (drop irrelevant ones)
    2. Drop rows with missing values (NaN = Not a Number)
    3. Remove duplicate songs (same track + same artist)
    4. Filter out very unpopular songs (likely noise/spam)
    5. Normalise the 'tempo' column to [0, 1] range — so it's on the
       same scale as valence, energy, etc. (which are already 0–1)

    WHY NORMALISE TEMPO?
    KNN measures distance between data points. If tempo is 0–200 and
    valence is 0–1, tempo would dominate the distance calculation just
    because of its larger scale — even if it's not more important.
    Normalising puts all features on equal footing.

    Args:
        df (pd.DataFrame): Raw DataFrame from load_dataset()

    Returns:
        pd.DataFrame: Clean, preprocessed DataFrame ready for modelling
    """
    print("\n  Cleaning dataset...")

    # STEP 1: Select only the columns we need
    keep_cols = [
        "track_name", "artists", "album_name", "track_genre", "popularity"
    ] + config.FEATURE_COLUMNS

    # Filter to only keep columns that actually exist in this CSV
    # (column names can differ slightly between dataset versions)
    keep_cols = [c for c in keep_cols if c in df.columns]
    df = df[keep_cols].copy()   # .copy() prevents pandas "SettingWithCopyWarning"

    # STEP 2: Drop rows where ANY value is missing
    # .isnull() returns True for each cell that is NaN
    # .any(axis=1) returns True for any row that has at least one NaN
    before = len(df)
    df = df.dropna()
    print(f"    Dropped {before - len(df):,} rows with missing values")

    # STEP 3: Remove exact duplicate songs (same name + same artist)
    before = len(df)
    df = df.drop_duplicates(subset=["track_name", "artists"])
    print(f"    Dropped {before - len(df):,} duplicate entries")

    # STEP 4: Filter out low-popularity tracks
    # These are often spam, test uploads, or obscure tracks with poor metadata
    before = len(df)
    df = df[df["popularity"] >= config.MIN_POPULARITY]
    print(f"    Dropped {before - len(df):,} tracks below popularity threshold "
          f"({config.MIN_POPULARITY})")

    # STEP 5: Normalise 'tempo' from its natural range [0, ~250 BPM] → [0, 1]
    # MIN-MAX NORMALISATION formula: x_norm = (x - min) / (max - min)
    # After this, the minimum tempo becomes 0.0 and the maximum becomes 1.0
    tempo_min = df["tempo"].min()
    tempo_max = df["tempo"].max()
    df["tempo"] = (df["tempo"] - tempo_min) / (tempo_max - tempo_min)

    # Similarly normalise 'loudness' from [-60, 0] dB → [0, 1]
    loud_min = df["loudness"].min()
    loud_max = df["loudness"].max()
    df["loudness"] = (df["loudness"] - loud_min) / (loud_max - loud_min)

    # Reset the DataFrame index after all the row drops
    # This gives clean integer indices: 0, 1, 2, 3, ...
    df = df.reset_index(drop=True)

    print(f"\n  Clean dataset shape: {len(df):,} rows × {df.shape[1]} columns")
    print(f"  Columns: {list(df.columns)}")

    return df


def explore_dataset(df):
    """
    Generates exploratory data analysis (EDA) plots.
    EDA = Understanding your data before modelling.

    We produce:
      1. Histograms of all audio features (distribution shapes)
      2. Correlation heatmap (how features relate to each other)
      3. Top genres by song count

    Args:
        df (pd.DataFrame): The cleaned DataFrame with emotion labels
    """
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    # ── Plot 1: Feature Distributions ──────────────────────────────────────
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle("Distribution of Spotify Audio Features",
                 fontsize=14, fontweight="bold")
    axes = axes.flat  # Flatten 2D array of axes into 1D for easy iteration

    feature_labels = {
        "valence":      "Valence\n(Musical Positiveness)",
        "energy":       "Energy\n(Intensity)",
        "danceability": "Danceability",
        "tempo":        "Tempo\n(Normalised BPM)",
        "acousticness": "Acousticness",
        "speechiness":  "Speechiness",
        "loudness":     "Loudness\n(Normalised dB)",
        "popularity":   "Popularity Score",
    }

    for i, (feature, label) in enumerate(feature_labels.items()):
        if feature in df.columns:
            ax = axes[i]
            ax.hist(df[feature], bins=50, color="#2563EB", edgecolor="white",
                    linewidth=0.4, alpha=0.85)
            ax.set_title(label, fontsize=10, fontweight="bold")
            ax.set_xlabel("Value")
            ax.set_ylabel("Count")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    plt.tight_layout()
    save_path = os.path.join(config.RESULTS_DIR, "feature_distributions.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"  Feature distribution plot saved → {save_path}")
    plt.show()

    # ── Plot 2: Correlation Heatmap ─────────────────────────────────────────
    # Correlation tells us: when feature A goes up, does feature B also go up?
    # +1 = perfect positive correlation, -1 = perfect negative, 0 = no relationship
    import seaborn as sns

    corr_matrix = df[config.FEATURE_COLUMNS].corr()  # Compute Pearson correlation

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        corr_matrix,
        annot=True,           # Show correlation values in each cell
        fmt=".2f",            # Format: 2 decimal places
        cmap="RdBu_r",        # Red-Blue colourmap (red = positive, blue = negative)
        vmin=-1, vmax=1,      # Force colour scale from -1 to +1
        square=True,
        linewidths=0.5,
        ax=ax
    )
    ax.set_title("Pearson Correlation Between Audio Features",
                 fontsize=13, fontweight="bold", pad=15)
    plt.tight_layout()
    save_path = os.path.join(config.RESULTS_DIR, "feature_correlation.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"  Correlation heatmap saved → {save_path}")
    plt.show()

    # ── Plot 3: Top 15 Genres ───────────────────────────────────────────────
    if "track_genre" in df.columns:
        top_genres = df["track_genre"].value_counts().head(15)

        fig, ax = plt.subplots(figsize=(11, 6))
        colours = plt.cm.tab20.colors[:15]   # Distinct colour palette
        bars = ax.barh(top_genres.index[::-1], top_genres.values[::-1],
                       color=colours[::-1], edgecolor="white")

        for bar, val in zip(bars, top_genres.values[::-1]):
            ax.text(bar.get_width() + 50, bar.get_y() + bar.get_height() / 2,
                    f"{val:,}", va="center", fontsize=9)

        ax.set_title("Top 15 Genres by Number of Songs",
                     fontsize=13, fontweight="bold")
        ax.set_xlabel("Number of Songs")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        save_path = os.path.join(config.RESULTS_DIR, "top_genres.png")
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Top genres chart saved → {save_path}")
        plt.show()


def prepare_features_and_labels(df):
    """
    Splits the DataFrame into:
      - X: Feature matrix (the audio feature values)
      - y: Label array (the emotion categories)

    This is the standard format that Scikit-learn ML models expect.

    Args:
        df (pd.DataFrame): DataFrame with emotion labels assigned

    Returns:
        X (np.ndarray): Shape (n_songs, n_features) — e.g., (80000, 7)
        y (np.ndarray): Shape (n_songs,)  — e.g., ["happy", "sad", "calm", ...]
    """
    # X = Feature matrix: select only the audio feature columns
    # .values converts the pandas DataFrame to a plain numpy array
    # numpy arrays are faster for ML operations than DataFrames
    X = df[config.FEATURE_COLUMNS].values

    # y = Label array: the emotion column
    y = df["emotion"].values

    print(f"  Feature matrix X shape : {X.shape}")
    print(f"  Label array   y shape  : {y.shape}")
    print(f"  Unique labels          : {np.unique(y)}")

    return X, y
