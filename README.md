# 🎵 Emotion-Based Music Recommendation Engine

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.2%2B-orange)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-1.5%2B-150458?logo=pandas)](https://pandas.pydata.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Dataset: Kaggle](https://img.shields.io/badge/Dataset-Kaggle-20BEFF?logo=kaggle)](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)

A Python-based music recommendation system that suggests songs based on the user's current emotional state. The system maps Spotify audio features (valence, energy, danceability, tempo) to five emotional categories using a K-Nearest Neighbours classifier, then retrieves the most representative songs for the detected emotion.

> 🎓 **Academic Project** — B.Sc. Computer Science, SRM University (2021)  
> Demonstrates applications of machine learning, data preprocessing, and exploratory data analysis using Python.

---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [The Science: Emotion and Music](#the-science-emotion-and-music)
- [Dataset](#dataset)
- [System Architecture](#system-architecture)
- [Emotion Mapping Model](#emotion-mapping-model)
- [Machine Learning: KNN Classifier](#machine-learning-knn-classifier)
- [Results](#results)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Key Learnings](#key-learnings)
- [References](#references)

---

## Project Overview

Music has a direct relationship with human emotion — we choose different songs depending on how we feel, and the songs we listen to can in turn influence our mood. This project builds a computational model of that relationship.

**Core Questions:**
1. Can we reliably classify a song's "emotional character" from its audio features alone?
2. Given a user's self-reported emotional state, can we recommend songs that match it?
3. How well does a simple, interpretable algorithm (KNN) perform on this task compared to random selection?

**Approach:** The system uses Spotify's pre-computed audio analysis features — particularly **valence** (musical positiveness) and **energy** (intensity) — grounded in Russell's Circumplex Model of Affect (1980) from affective psychology.

---

## The Science: Emotion and Music

The emotional content of music can be modelled along two primary psychological dimensions:

```
        HIGH ENERGY (≥ 0.6)
               │
    ANGRY      │      ENERGETIC
  (dark +      │      (intense +
   intense)    │       active)
               │
───────────────┼──────────────────── VALENCE →
  (negative)   │                   (positive)
               │
    SAD        │      CALM
  (slow +      │      (gentle +
   dark)       │       peaceful)
               │
        LOW ENERGY (< 0.6)
```

This mapping is based on the **Valence-Arousal Model** widely used in music information retrieval (MIR) research. Spotify uses a similar framework for their internal mood playlist curation.

**The five emotions modelled in this project:**

| Emotion | Valence | Energy | Typical Genres |
|---------|---------|--------|----------------|
| 😄 Happy | High (≥ 0.6) | High (≥ 0.6) | Pop, Dance, Feel-good |
| 😢 Sad | Low (< 0.4) | Low (< 0.5) | Ballads, Blues, Indie |
| ⚡ Energetic | Medium | High (≥ 0.6) | Rock, EDM, Workout |
| 😌 Calm | High (≥ 0.5) | Low (< 0.5) | Acoustic, Lo-fi, Ambient |
| 😠 Angry | Very Low (< 0.2) | Very High (≥ 0.7) | Metal, Hardcore, Aggressive Rap |

---

## Dataset

**Source:** [Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) (Kaggle)  
**Size:** ~114,000 tracks across 125 genres  
**Format:** CSV with 20 columns

**Key Audio Features Used:**

| Feature | Range | Description |
|---------|-------|-------------|
| `valence` | 0.0 – 1.0 | Musical positiveness (happy ↔ sad) |
| `energy` | 0.0 – 1.0 | Perceptual intensity and activity |
| `danceability` | 0.0 – 1.0 | Suitability for dancing |
| `tempo` | 0 – ~250 BPM | Speed (normalised to 0–1 in preprocessing) |
| `acousticness` | 0.0 – 1.0 | Likelihood of acoustic instruments |
| `speechiness` | 0.0 – 1.0 | Presence of spoken words |
| `loudness` | –60 – 0 dB | Overall loudness (normalised to 0–1) |

**Preprocessing steps applied:**
- Removed rows with missing values
- Removed duplicate tracks (same title + artist)
- Filtered out tracks with popularity < 20 (spam/noise removal)
- Min-max normalised tempo and loudness to [0, 1] range
- Applied StandardScaler before KNN training

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                       USER INPUT                             │
│              "I'm feeling SAD right now"                     │
└─────────────────────────────┬───────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    EMOTION MAPPER                            │
│   Maps user emotion → expected audio feature profile        │
│   "sad" = low valence (0.2) + low energy (0.3) + ...        │
└─────────────────────────────┬───────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                 SONG DATABASE (114,000 tracks)               │
│   Each song labelled with emotion via Valence-Energy model   │
│   Filter: keep only "sad" labelled songs                     │
└─────────────────────────────┬───────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│               KNN RANKING ENGINE                             │
│   Compute Euclidean distance to emotion centroid             │
│   Sort by: distance (asc) → popularity (desc)               │
└─────────────────────────────┬───────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    TOP 10 RECOMMENDATIONS                    │
│   Ranked songs most representative of the target emotion     │
└─────────────────────────────────────────────────────────────┘
```

---

## Machine Learning: KNN Classifier

**Algorithm:** K-Nearest Neighbours (k=7, Euclidean distance, distance-weighted voting)

**Why KNN?**
- Highly interpretable: predictions are directly explained by nearest neighbours
- No training time (lazy learner) — stores training data and queries at inference
- Naturally captures local audio feature patterns (similar songs cluster together)
- Well-suited to feature spaces where proximity is semantically meaningful

**Training pipeline:**
```
Raw Features (7 dims) → StandardScaler → KNN Fit → Pickle (save to disk)
```

**Evaluation:**
- 80/20 stratified train/test split
- 5-fold cross-validation for robust accuracy estimate
- Metrics: accuracy, per-class precision/recall/F1, confusion matrix, ROC-AUC

---

## Results

> Run `train_model.py` to generate these plots in the `results/` folder.

| Output File | Description |
|---|---|
| `emotion_space.png` | Valence-Energy scatter plot coloured by emotion (5,000 sample) |
| `feature_distributions.png` | Histograms of all 7 audio features |
| `feature_correlation.png` | Pearson correlation heatmap |
| `top_genres.png` | Top 15 genres by song count |
| `confusion_matrix.png` | KNN classifier evaluation matrix |

**Expected KNN accuracy:** ~85–92% depending on dataset version and preprocessing.

---

## Project Structure

```
emotion-music-recommender/
│
├── config.py           ← All settings (paths, hyperparameters, colour codes)
├── data_loader.py      ← Dataset loading, cleaning, normalisation, EDA plots
├── emotion_mapper.py   ← Valence-Energy → emotion label mapping logic
├── recommender.py      ← KNN training, evaluation, recommendation engine
├── train_model.py      ← Run once to train and save the model
├── app.py              ← Interactive CLI recommendation application
│
├── data/               ← Dataset folder (NOT on GitHub — download from Kaggle)
│   └── tracks.csv
│
├── results/            ← Auto-generated plots and saved model
│   ├── knn_emotion_model.pkl
│   ├── feature_scaler.pkl
│   ├── emotion_space.png
│   ├── confusion_matrix.png
│   └── ...
│
├── requirements.txt    ← Python dependencies
└── .gitignore
```

---

## Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/ashwinsukumar/emotion-music-recommender.git
cd emotion-music-recommender
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
1. Go to: https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset
2. Click **Download** (free Kaggle account required)
3. Extract and rename the CSV file to `tracks.csv`
4. Place it in the `data/` folder:
```
emotion-music-recommender/
└── data/
    └── tracks.csv   ← here
```

---

## Usage

### Step 1 — Train the model (run once)
```bash
python train_model.py
```
This loads the dataset, assigns emotion labels, trains the KNN model, and saves everything to `results/`.

### Step 2 — Start the recommendation app
```bash
python app.py
```

**Sample session:**
```
  ╔══════════════════════════════════════════════════════════════╗
  ║         🎵  Emotion-Based Music Recommendation Engine        ║
  ╚══════════════════════════════════════════════════════════════╝

  How are you feeling right now?
    [1]  😄  Happy / Joyful
    [2]  😢  Sad / Melancholic
    [3]  ⚡  Energetic / Motivated
    [4]  😌  Calm / Relaxed
    [5]  😠  Angry / Frustrated

  Enter your choice (1–5): 3

  ⚡  Top 10 Songs for your ENERGETIC mood
  ──────────────────────────────────────────
   1.  Mr. Brightside
       Artist  : The Killers
       Genre   : rock  |  Popularity: 87/100
       Valence : 0.25  Energy: 0.93  Danceability: 0.36
  ...
```

---

## Key Learnings

- **Russell's Circumplex Model** provides a scientific, psychologically validated basis for emotion-to-audio-feature mapping — this is what separates a thoughtful project from a random ML demo.

- **Feature normalisation** is essential for distance-based algorithms like KNN. Without it, features with different scales corrupt the distance metric entirely.

- **Stratified train/test splitting** ensures that minority classes (e.g., "angry") are proportionally represented in both train and test sets — preventing misleadingly high accuracy from predicting only the majority class.

- **Cross-validation** gives a more honest estimate of real-world model performance than a single train/test split, especially on smaller datasets.

- **Pandas `.apply()`** is a powerful pattern for row-wise operations on large DataFrames, replacing slow Python loops with optimised vectorised operations.

---

## References

1. Russell, J. A. (1980). **A circumplex model of affect**. *Journal of Personality and Social Psychology*, 39(6), 1161–1178.

2. Eerola, T., & Vuoskoski, J. K. (2011). **A comparison of the discrete and dimensional models of emotion in music**. *Psychology of Music*, 39(1), 18–49.

3. Spotify for Developers. (2023). **Audio Features Object**. https://developer.spotify.com/documentation/web-api/reference/get-audio-features

4. Maharshi Pandya. (2023). **Spotify Tracks Dataset** [Data set]. Kaggle. https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset

5. Pedregosa, F. et al. (2011). **Scikit-learn: Machine Learning in Python**. *JMLR*, 12, 2825–2830.

---

## Author

**Ashwin Sukumar**  
B.Sc. Computer Science, SRM University (2021)  
Senior Data Analyst | Aspiring Graduate Researcher

📧 ashwinachu179@gmail.com  
🔗 [LinkedIn](https://linkedin.com/in/ashwinsukumar) | [GitHub](https://github.com/ashwinsukumar)

---

*MIT License*
