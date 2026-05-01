# =============================================================================
# app.py — Emotion-Based Music Recommendation Engine
# Author: Ashwin Sukumar
# =============================================================================
# This is the main user-facing application.
# Run this script to get personalised song recommendations.
#
# HOW TO RUN (after running train_model.py at least once):
#   python app.py
#
# WHAT HAPPENS:
#   1. Loads the trained KNN model from disk
#   2. Loads and prepares the song database
#   3. Asks the user how they feel
#   4. Recommends top 10 songs that match their emotion
#   5. Asks if they want another recommendation
# =============================================================================

import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

from data_loader    import load_dataset, clean_dataset, prepare_features_and_labels
from emotion_mapper import label_dataset, get_emotion_from_user
from recommender    import load_model_and_scaler, recommend_songs, display_recommendations


def print_banner():
    """Prints a welcome banner to the terminal."""
    print(f"\n{config.COLOUR_BOLD}{config.COLOUR_BLUE}")
    print("  ╔══════════════════════════════════════════════════════════════╗")
    print("  ║         🎵  Emotion-Based Music Recommendation Engine        ║")
    print("  ║                                                              ║")
    print("  ║   Tell us how you feel — we'll find the perfect playlist.   ║")
    print("  ║                                                              ║")
    print("  ║   Built with: Python  |  Pandas  |  NumPy  |  Scikit-learn  ║")
    print("  ╚══════════════════════════════════════════════════════════════╝")
    print(f"{config.COLOUR_RESET}\n")


def load_and_prepare_data():
    """
    Loads, cleans, and labels the song database.
    This runs once when the app starts.

    Returns:
        pd.DataFrame: Full song database with emotion labels
    """
    print("  Loading song database...")
    df = load_dataset()
    df = clean_dataset(df)
    df = label_dataset(df)
    return df


def run_app():
    """
    Main application loop.
    Continuously asks the user for their emotion and recommends songs
    until they choose to exit.
    """
    print_banner()

    # ── Load model and song database ──────────────────────────────────────
    print(f"  {config.COLOUR_YELLOW}Initialising system...{config.COLOUR_RESET}")

    try:
        model, scaler = load_model_and_scaler()
        print(f"  {config.COLOUR_GREEN}✓ KNN model loaded{config.COLOUR_RESET}")
    except FileNotFoundError:
        print(f"\n  {config.COLOUR_RED}✗ Trained model not found.")
        print(f"  Please run this first:  python train_model.py{config.COLOUR_RESET}\n")
        sys.exit(1)

    df = load_and_prepare_data()
    print(f"  {config.COLOUR_GREEN}✓ {len(df):,} songs loaded{config.COLOUR_RESET}\n")

    # ── Main recommendation loop ──────────────────────────────────────────
    while True:

        # Ask how the user feels
        emotion = get_emotion_from_user()

        # Find matching songs
        print(f"\n  Searching for {config.EMOTION_EMOJI[emotion]} "
              f"{emotion} songs...")
        time.sleep(0.5)   # Small pause for dramatic effect

        recommendations = recommend_songs(df, emotion, model, scaler)

        if recommendations.empty:
            print(f"\n  No songs found for '{emotion}'. Try a different emotion.")
        else:
            display_recommendations(recommendations, emotion)

        # Ask if the user wants another recommendation
        print(f"\n  {config.COLOUR_BOLD}Would you like another recommendation?{config.COLOUR_RESET}")
        print("    [1]  Yes — pick a different emotion")
        print("    [2]  No  — exit")

        while True:
            again = input("\n  Your choice (1 or 2): ").strip()
            if again in ["1", "2"]:
                break
            print(f"  {config.COLOUR_RED}Please enter 1 or 2.{config.COLOUR_RESET}")

        if again == "2":
            print(f"\n  {config.COLOUR_GREEN}Thanks for using the Music Recommender! 🎵{config.COLOUR_RESET}\n")
            break
        else:
            print("\n" + "─" * 66 + "\n")


if __name__ == "__main__":
    run_app()
