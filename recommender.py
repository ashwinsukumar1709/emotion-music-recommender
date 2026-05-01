# =============================================================================
# recommender.py — Emotion-Based Music Recommendation Engine
# Author: Ashwin Sukumar
# =============================================================================
# This file contains the ML model (KNN classifier) and the recommendation logic.
#
# ALGORITHM: K-Nearest Neighbours (KNN)
# ─────────────────────────────────────────────────────────────────────────────
# KNN is one of the most intuitive machine learning algorithms.
# The core idea: "a song is emotionally similar to its nearest neighbours
# in the audio feature space."
#
# HOW IT WORKS:
#   1. We represent each song as a point in 7-dimensional space
#      (one dimension per audio feature: valence, energy, danceability, etc.)
#   2. When we want to classify a new song, we find its K=7 nearest
#      neighbours — the 7 songs most similar in audio feature space.
#   3. The majority emotion among those 7 neighbours = the predicted emotion.
#
# EXAMPLE: A song with valence=0.85, energy=0.90 will have neighbours that are
#          also high-valence and high-energy → majority emotion = "happy" ✓
#
# WHY KNN FOR THIS TASK?
#   • No complex mathematical assumptions about data distribution
#   • Naturally captures local patterns (similar songs cluster together)
#   • Interpretable: you can always ask "what are the nearest songs?"
#   • Works well when features are meaningful distances (which audio features are)
# =============================================================================

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle   # For saving and loading the trained model

from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
import seaborn as sns


def train_model(X, y):
    """
    Trains a K-Nearest Neighbours classifier on the song features.

    STEPS:
      1. Split data into train (80%) and test (20%) sets
      2. Scale features using StandardScaler
      3. Train the KNN model
      4. Evaluate on the test set
      5. Save the trained model to disk

    Args:
        X (np.ndarray): Feature matrix, shape (n_songs, 7)
        y (np.ndarray): Emotion labels, shape (n_songs,)

    Returns:
        model: Trained KNeighborsClassifier
        scaler: Fitted StandardScaler (needed to transform new inputs)
        X_test, y_test: Held-out test data for evaluation
    """
    print("\n" + "=" * 55)
    print("  Training KNN Emotion Classifier")
    print("=" * 55)

    # ── STEP 1: Train/Test Split ──────────────────────────────────────────
    # We split the data BEFORE scaling to prevent "data leakage".
    # DATA LEAKAGE = accidentally using information from the test set
    # during training (leads to artificially inflated accuracy scores).
    #
    # train_test_split() randomly shuffles and splits the data.
    # test_size=0.2 means 20% goes to test, 80% to training.
    # stratify=y ensures each emotion class is proportionally represented
    # in both splits (important when classes have different sizes).
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_SEED,
        stratify=y            # Preserve class proportions in both splits
    )
    print(f"\n  Training samples : {len(X_train):,}")
    print(f"  Test samples     : {len(X_test):,}")

    # ── STEP 2: Feature Scaling ───────────────────────────────────────────
    # StandardScaler transforms each feature to have:
    #   mean = 0,  standard deviation = 1
    #
    # FORMULA: x_scaled = (x - mean) / std_dev
    #
    # WHY SCALE?
    # KNN computes Euclidean distance between points. Without scaling,
    # features with larger ranges dominate the distance calculation.
    # Even though we already normalised tempo and loudness in data_loader.py,
    # scaling ensures ALL features contribute equally to distance.
    #
    # IMPORTANT: .fit() is called ONLY on training data (learns mean + std from train).
    # .transform() applies the scaling. We use .fit_transform() on train data,
    # and ONLY .transform() on test data (using the train statistics).
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)   # Learn AND transform
    X_test_scaled  = scaler.transform(X_test)         # Transform ONLY (no re-fitting)

    print(f"\n  Feature scaling applied (StandardScaler)")
    print(f"  Feature means (after scaling): "
          f"{np.round(X_train_scaled.mean(axis=0), 2)}")

    # ── STEP 3: Train KNN Model ───────────────────────────────────────────
    # n_neighbors=7: consider 7 nearest neighbours when predicting
    # metric='euclidean': measure distance as straight-line distance
    #   Euclidean distance between points A and B in n dimensions:
    #   d = sqrt( (a1-b1)² + (a2-b2)² + ... + (an-bn)² )
    # weights='distance': nearer neighbours have more vote than far ones
    #   (weighted majority voting instead of simple majority)
    print(f"\n  Training KNN (k={config.KNN_NEIGHBOURS}, "
          f"metric=euclidean, weights=distance)...")

    model = KNeighborsClassifier(
        n_neighbors=config.KNN_NEIGHBOURS,
        metric="euclidean",
        weights="distance",    # Closer neighbours have more influence
        n_jobs=-1              # Use all available CPU cores (parallel)
    )
    model.fit(X_train_scaled, y_train)   # This is the actual "training"
    print("  Training complete!")

    # ── STEP 4: Evaluate on Test Set ──────────────────────────────────────
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\n  Test Set Accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)")
    print("\n  Classification Report:")
    print("  " + "-" * 55)
    print(classification_report(
        y_test, y_pred,
        target_names=[e.capitalize() for e in config.EMOTION_LABELS]
    ))

    # ── Cross-validation (bonus: more robust accuracy estimate) ──────────
    # Instead of one train/test split, we do 5 different splits and average.
    # This gives a more reliable estimate of real-world performance.
    print("  5-Fold Cross-Validation...")
    cv_scores = cross_val_score(
        KNeighborsClassifier(n_neighbors=config.KNN_NEIGHBOURS,
                             metric="euclidean", weights="distance"),
        scaler.transform(X),   # Scale all data with the fitted scaler
        y,
        cv=5,                  # 5 folds
        scoring="accuracy",
        n_jobs=-1
    )
    print(f"  CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"  Per-fold:    {np.round(cv_scores, 4)}")

    # ── STEP 5: Save Model and Scaler ─────────────────────────────────────
    # We use Python's pickle module to serialise (save) the model object.
    # This lets us reload the trained model later without re-training.
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    with open(config.MODEL_PATH, "wb") as f:       # "wb" = write binary
        pickle.dump(model, f)
    with open(config.SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)

    print(f"\n  Model saved  → {config.MODEL_PATH}")
    print(f"  Scaler saved → {config.SCALER_PATH}")

    return model, scaler, X_test_scaled, y_test


def load_model_and_scaler():
    """
    Loads the previously trained KNN model and scaler from disk.
    Called by recommend() so we don't retrain every time.

    Returns:
        model: Loaded KNeighborsClassifier
        scaler: Loaded StandardScaler
    """
    if not os.path.exists(config.MODEL_PATH):
        raise FileNotFoundError(
            f"No saved model found at {config.MODEL_PATH}.\n"
            "Please run: python train_model.py"
        )

    with open(config.MODEL_PATH, "rb") as f:      # "rb" = read binary
        model = pickle.load(f)
    with open(config.SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    return model, scaler


def plot_evaluation(model, scaler, X_test_scaled, y_test, save_dir=None):
    """
    Creates two evaluation plots:
      1. Confusion matrix
      2. Accuracy by emotion bar chart

    Args:
        model: Trained KNN classifier
        scaler: Fitted StandardScaler
        X_test_scaled: Scaled test features
        y_test: True emotion labels for test set
        save_dir (str): Directory to save plots
    """
    save_dir = save_dir or config.RESULTS_DIR
    os.makedirs(save_dir, exist_ok=True)

    y_pred = model.predict(X_test_scaled)

    # ── Confusion Matrix ─────────────────────────────────────────────────
    cm = confusion_matrix(y_test, y_pred, labels=config.EMOTION_LABELS)
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle("KNN Emotion Classifier — Evaluation",
                 fontsize=14, fontweight="bold")

    for ax, data, title, fmt in zip(
        axes, [cm, cm_norm], ["Raw Counts", "Normalised"], ["d", ".2f"]
    ):
        sns.heatmap(data, annot=True, fmt=fmt, cmap="YlOrRd",
                    xticklabels=[e.capitalize() for e in config.EMOTION_LABELS],
                    yticklabels=[e.capitalize() for e in config.EMOTION_LABELS],
                    linewidths=0.5, ax=ax)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_ylabel("True Emotion",      fontsize=11)
        ax.set_xlabel("Predicted Emotion", fontsize=11)
        ax.tick_params(axis="x", rotation=30)

    plt.tight_layout()
    save_path = os.path.join(save_dir, "confusion_matrix.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"  Confusion matrix saved → {save_path}")
    plt.show()


def recommend_songs(df, emotion, model, scaler, n=None):
    """
    Finds the top N songs that match a given emotion.

    HOW IT WORKS:
      1. Filter the song database to only songs labelled with this emotion.
      2. For each candidate song, compute its distance to the "ideal" song
         for this emotion (the centroid = average feature vector).
      3. Sort by distance (closest = most representative of the emotion).
      4. Return the top N songs.

    Args:
        df (pd.DataFrame): Full song database with emotion labels
        emotion (str): Target emotion (e.g., "happy")
        model: Trained KNN model (used to verify predictions)
        scaler: Fitted StandardScaler
        n (int): Number of recommendations to return

    Returns:
        pd.DataFrame: Top N recommended songs with their features
    """
    n = n or config.TOP_N_RECOMMENDATIONS

    # Filter to songs with the matching emotion label
    emotion_songs = df[df["emotion"] == emotion].copy()

    if len(emotion_songs) == 0:
        print(f"  No songs found for emotion: {emotion}")
        return pd.DataFrame()

    # Get feature vectors for all emotion-matching songs
    X_emotion = emotion_songs[config.FEATURE_COLUMNS].values

    # Scale with the fitted scaler
    X_emotion_scaled = scaler.transform(X_emotion)

    # Compute the "centroid" = mean feature vector across all emotion songs
    # This represents the "most typical" happy/sad/etc. song
    centroid = X_emotion_scaled.mean(axis=0, keepdims=True)

    # Euclidean distance from each song to the centroid
    # np.linalg.norm computes the L2 (Euclidean) norm
    # The smaller the distance, the more "typical" the emotion song is
    distances = np.linalg.norm(X_emotion_scaled - centroid, axis=1)

    # Add distance scores to the DataFrame
    emotion_songs = emotion_songs.copy()
    emotion_songs["distance_to_centroid"] = distances

    # Sort by:
    #   1. Distance to centroid (ascending = most representative first)
    #   2. Popularity (descending = more popular songs first, as tiebreaker)
    emotion_songs = emotion_songs.sort_values(
        ["distance_to_centroid", "popularity"],
        ascending=[True, False]
    )

    # Select the top N recommendations
    recommendations = emotion_songs.head(n)[
        ["track_name", "artists", "album_name", "track_genre",
         "popularity", "valence", "energy", "danceability"]
    ].reset_index(drop=True)

    return recommendations


def display_recommendations(recommendations, emotion):
    """
    Prints the song recommendations to the terminal in a formatted table.

    Args:
        recommendations (pd.DataFrame): Output of recommend_songs()
        emotion (str): The target emotion
    """
    emoji  = config.EMOTION_EMOJI.get(emotion, "")
    colour = config.COLOUR_GREEN

    print(f"\n{config.COLOUR_BOLD}{colour}")
    print(f"  ╔══════════════════════════════════════════════════════════════╗")
    print(f"  ║  {emoji}  Top {config.TOP_N_RECOMMENDATIONS} Songs for your "
          f"{emotion.upper()} mood{' '*(34-len(emotion))}║")
    print(f"  ╠══════════════════════════════════════════════════════════════╣{config.COLOUR_RESET}")

    for i, row in recommendations.iterrows():
        print(f"  {config.COLOUR_BOLD}  {i+1:>2}.{config.COLOUR_RESET}  "
              f"{config.COLOUR_CYAN}{row['track_name'][:40]:<40}{config.COLOUR_RESET}")
        print(f"        Artist  : {row['artists'][:45]}")
        print(f"        Genre   : {row['track_genre']}  "
              f"|  Popularity: {int(row['popularity'])}/100")
        print(f"        Valence : {row['valence']:.2f}  "
              f"Energy: {row['energy']:.2f}  "
              f"Danceability: {row['danceability']:.2f}")
        print()

    print(f"  {config.COLOUR_BOLD}  ──────────────────────────────────────────────────────{config.COLOUR_RESET}")
