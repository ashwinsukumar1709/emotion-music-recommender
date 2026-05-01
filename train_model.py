# =============================================================================
# train_model.py — Emotion-Based Music Recommendation Engine
# Author: Ashwin Sukumar
# =============================================================================
# Run this script ONCE to build and save the trained model.
#
# HOW TO RUN:
#   python train_model.py
#
# WHAT IT DOES:
#   1. Loads and cleans the Spotify dataset
#   2. Assigns emotion labels to every song
#   3. Runs exploratory data analysis (saves plots to results/)
#   4. Trains the KNN emotion classifier
#   5. Evaluates accuracy and saves results
#   6. Saves the trained model to results/knn_emotion_model.pkl
# =============================================================================

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

from data_loader    import load_dataset, clean_dataset, explore_dataset, prepare_features_and_labels
from emotion_mapper import label_dataset, plot_emotion_space
from recommender    import train_model, plot_evaluation


def main():
    print("\n" + "=" * 60)
    print("  Emotion-Based Music Recommender — Model Training")
    print("=" * 60)

    # ── STEP 1: Load and clean the dataset ──
    print("\n[1/5] Loading dataset...")
    df = load_dataset()

    print("\n[2/5] Cleaning data...")
    df = clean_dataset(df)

    # ── STEP 2: Assign emotion labels ──
    print("\n[3/5] Assigning emotion labels...")
    df = label_dataset(df)

    # ── STEP 3: Exploratory data analysis ──
    print("\n[4/5] Generating EDA plots...")
    explore_dataset(df)

    save_path = os.path.join(config.RESULTS_DIR, "emotion_space.png")
    plot_emotion_space(df, save_path=save_path)

    # ── STEP 4: Prepare features and train the model ──
    print("\n[5/5] Training model...")
    X, y = prepare_features_and_labels(df)
    model, scaler, X_test_scaled, y_test = train_model(X, y)

    # ── STEP 5: Plot evaluation ──
    plot_evaluation(model, scaler, X_test_scaled, y_test)

    print("\n" + "=" * 60)
    print("  Training Complete!")
    print("  Now run:  python app.py   to start the recommender")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
