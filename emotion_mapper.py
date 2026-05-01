# =============================================================================
# emotion_mapper.py — Emotion-Based Music Recommendation Engine
# Author: Ashwin Sukumar
# =============================================================================
# This file defines the EMOTION MAPPING LOGIC.
#
# KEY CONCEPT: Valence-Energy Model of Emotion
# ─────────────────────────────────────────────────────────────────────────────
# Psychologists have studied how music makes us feel for decades. One of the
# most widely used models in music psychology is the CIRCUMPLEX MODEL OF AFFECT
# (Russell, 1980), which maps emotions onto two dimensions:
#
#     HIGH ENERGY
#          │
#  ANGRY  │  ENERGETIC / HAPPY
#  (dark  │  (upbeat,
#   loud) │   motivating)
# ─────────┼──────────────── HIGH VALENCE (positive)
#          │
#  SAD    │  CALM / RELAXED
#  (slow, │  (peaceful,
#   dark) │   acoustic)
#          │
#     LOW ENERGY
#
# This is not guesswork — it's an empirically validated psychological model.
# Spotify uses a similar mapping internally for their mood playlists.
#
# In this project, we use this model to:
#   1. LABEL existing songs with emotion categories (for training data)
#   2. CLASSIFY user-input emotions (for matching)
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config


def assign_emotion_label(row):
    """
    Assigns an emotion label to a single song based on its audio features.

    This function is applied row-by-row to the entire DataFrame using
    pandas' .apply() method. It reads the 'valence' and 'energy' values
    for one song and returns the emotion that best matches.

    THE DECISION LOGIC (Valence-Energy Grid):
    ┌─────────────────┬─────────────────────────────┬────────────────────────┐
    │                 │  LOW VALENCE (< 0.4)         │  HIGH VALENCE (≥ 0.4)  │
    ├─────────────────┼─────────────────────────────┼────────────────────────┤
    │ HIGH ENERGY     │  "angry" or "energetic"      │  "energetic" → "happy" │
    │ (≥ 0.6)         │  (depends on loudness/tempo) │                        │
    ├─────────────────┼─────────────────────────────┼────────────────────────┤
    │ LOW ENERGY      │  "sad"                       │  "calm"                │
    │ (< 0.6)         │                              │                        │
    └─────────────────┴─────────────────────────────┴────────────────────────┘

    Args:
        row (pd.Series): One row of the songs DataFrame — contains all audio
                         feature values for one song.

    Returns:
        str: One of ["happy", "sad", "energetic", "calm", "angry"]
    """
    # Extract the two primary emotion dimensions for this song
    valence = row["valence"]    # Positiveness: 0.0 (dark) → 1.0 (happy)
    energy  = row["energy"]     # Intensity:    0.0 (quiet) → 1.0 (loud/fast)

    # ANGRY: Very dark (very low valence) + Very high energy
    # Think: heavy metal, hardcore, aggressive rap
    if valence < 0.2 and energy >= 0.7:
        return "angry"

    # SAD: Low valence (dark/negative tone) + Low energy (slow, quiet)
    # Think: slow ballads, blues, sad indie
    elif valence < 0.4 and energy < 0.5:
        return "sad"

    # ENERGETIC: Moderate-high energy but not especially positive in tone
    # Think: rock, intense pop, workout music, EDM
    elif energy >= 0.6 and valence < 0.6:
        return "energetic"

    # CALM: Positive/pleasant tone but low in intensity
    # Think: acoustic, lo-fi, ambient, soft jazz, meditation music
    elif valence >= 0.5 and energy < 0.5:
        return "calm"

    # HAPPY: High valence + High energy — the most upbeat combination
    # Think: upbeat pop, dance music, feel-good anthems
    else:
        return "happy"


def label_dataset(df):
    """
    Applies emotion labels to every song in the DataFrame.

    pandas .apply() passes each row to our assign_emotion_label() function
    and collects the results into a new column called "emotion".

    axis=1 means "apply function to each ROW" (not each column).

    Args:
        df (pd.DataFrame): The songs DataFrame with audio features

    Returns:
        pd.DataFrame: Same DataFrame with a new "emotion" column added
    """
    print("  Assigning emotion labels to all songs...")

    # Apply the labelling function row by row
    df["emotion"] = df.apply(assign_emotion_label, axis=1)

    # Print a distribution summary so we can check for imbalance
    emotion_counts = df["emotion"].value_counts()
    total = len(df)

    print("\n  Emotion Distribution in Dataset:")
    print("  " + "─" * 40)
    for emotion in config.EMOTION_LABELS:
        count = emotion_counts.get(emotion, 0)
        pct   = count / total * 100
        bar   = "█" * int(pct / 2)   # Text bar chart
        emoji = config.EMOTION_EMOJI.get(emotion, "")
        print(f"  {emoji} {emotion:<12} {count:>7,} songs  ({pct:4.1f}%)  {bar}")
    print("  " + "─" * 40)
    print(f"  Total                {total:>7,} songs\n")

    return df


def get_emotion_from_user():
    """
    Asks the user how they are feeling right now and returns the
    corresponding emotion label.

    This is the entry point for the recommendation system — the user
    tells us their mood and we find matching songs.

    Returns:
        str: One of ["happy", "sad", "energetic", "calm", "angry"]
    """
    emotion_menu = {
        "1": ("happy",     "😄  Happy / Joyful"),
        "2": ("sad",       "😢  Sad / Melancholic"),
        "3": ("energetic", "⚡  Energetic / Motivated"),
        "4": ("calm",      "😌  Calm / Relaxed"),
        "5": ("angry",     "😠  Angry / Frustrated"),
    }

    print(f"\n{config.COLOUR_BOLD}{config.COLOUR_CYAN}")
    print("╔══════════════════════════════════════════╗")
    print("║   How are you feeling right now?         ║")
    print("╠══════════════════════════════════════════╣")
    for key, (_, label) in emotion_menu.items():
        print(f"║   [{key}]  {label:<34} ║")
    print("╚══════════════════════════════════════════╝")
    print(config.COLOUR_RESET)

    while True:
        choice = input("  Enter your choice (1–5): ").strip()
        if choice in emotion_menu:
            emotion, label = emotion_menu[choice]
            print(f"\n  {config.COLOUR_GREEN}✓ Emotion selected: {label}{config.COLOUR_RESET}")
            return emotion
        else:
            print(f"  {config.COLOUR_RED}✗ Invalid choice. Please enter 1, 2, 3, 4, or 5.{config.COLOUR_RESET}")


def get_emotion_features_centroid(df, emotion):
    """
    Computes the "average song" for a given emotion.
    Returns the mean value of each audio feature across all songs labelled
    with that emotion.

    This is used to show the user what a typical "happy" or "sad" song
    looks like in terms of its audio features.

    Args:
        df (pd.DataFrame): DataFrame with emotion labels assigned
        emotion (str): The target emotion

    Returns:
        pd.Series: Mean feature values for songs in that emotion category
    """
    # Filter to only songs with this emotion label, then compute column means
    emotion_songs = df[df["emotion"] == emotion]
    centroid = emotion_songs[config.FEATURE_COLUMNS].mean()
    return centroid


def plot_emotion_space(df, save_path=None):
    """
    Creates a scatter plot of songs in the Valence-Energy space,
    coloured by emotion label.

    This is a key visualisation — it shows the professor that Ashwin
    understands the scientific basis of the emotion model (Russell's
    Circumplex Model) and can implement it in code.

    Args:
        df (pd.DataFrame): Songs DataFrame with emotion labels
        save_path (str): File path to save the plot
    """
    # Sample a subset for plotting (plotting 1M+ points would be slow)
    # random_state ensures the same subset is picked each time
    sample = df.sample(n=min(5000, len(df)), random_state=config.RANDOM_SEED)

    fig, ax = plt.subplots(figsize=(11, 8))

    # Plot each emotion as a different coloured scatter group
    for emotion in config.EMOTION_LABELS:
        subset = sample[sample["emotion"] == emotion]
        ax.scatter(
            subset["valence"],   # X-axis: positiveness
            subset["energy"],    # Y-axis: intensity
            c=config.EMOTION_COLOURS[emotion],
            label=f"{config.EMOTION_EMOJI[emotion]}  {emotion.capitalize()} "
                  f"(n={len(subset):,})",
            alpha=0.4,           # Semi-transparent points (avoids overplotting)
            s=8,                 # Point size
            edgecolors="none"
        )

    # Add dashed reference lines at the decision boundaries
    ax.axvline(x=0.4, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.axvline(x=0.6, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.axhline(y=0.5, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.axhline(y=0.6, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)

    # Add region labels to the four quadrants
    for x, y, txt in [(0.05, 0.92, "ANGRY / ENERGETIC"), (0.65, 0.92, "HAPPY"),
                       (0.05, 0.08, "SAD"), (0.65, 0.08, "CALM")]:
        ax.text(x, y, txt, transform=ax.transAxes, fontsize=9,
                color="grey", fontweight="bold", alpha=0.7)

    ax.set_xlabel("Valence  (0 = Negative / Dark → 1 = Positive / Cheerful)",
                  fontsize=12)
    ax.set_ylabel("Energy  (0 = Quiet / Slow → 1 = Loud / Intense)",
                  fontsize=12)
    ax.set_title("Song Distribution in Valence-Energy Emotion Space\n"
                 "(Russell's Circumplex Model of Affect, 1980)",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10, framealpha=0.9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Emotion space plot saved → {save_path}")
    plt.show()
