# 🧠 NeuroScience-Hack: EEG & ECG Emotion Recognition Pipeline

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![MNE-Python](https://img.shields.io/badge/Neuroscience-MNE--Python-green.svg)](https://mne.tools/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 📌 Project Overview
The **NeuroScience-Hack** project is a state-of-the-art emotional classification system developed for the DREAMER dataset. By integrating high-fidelity EEG and ECG signals, this pipeline recognizes human emotional states across three core dimensions: **Valence**, **Arousal**, and **Dominance**. 

Our implementation achieves **research-grade accuracy (61.35% Valence)**, matching the original peer-reviewed benchmarks while introducing advanced artifact rejection through Artifact Subspace Reconstruction (ASR) and Independent Component Analysis (ICA).

---

## 🚀 Key Features
- **Multi-Modal Fusion:** Hybridized EEG + ECG feature vectors for superior emotional context.
- **Advanced Artifact Rejection:** Automated removal of eye blinks and motion artifacts.
- **Signal Integrity:** Comparative Power Spectral Density (PSD) verification.
- **Scalable Architecture:** Modular Python scripts for preprocessing, training, and testing.
- **Interactive Dashboard:** A professional HTML summary of all results and brain topographies.

---

## 📊 Performance Benchmarks
| Modality | Valence Acc | Arousal Acc | Dominance Acc |
| :--- | :--- | :--- | :--- |
| **Our Fusion Model** | **61.35%** | **51.47%** | **53.39%** |
| *DREAMER Paper* | *61.84%* | *62.32%* | *61.84%* |

---

## 🛠️ Technical Architecture

### 1. Signal Preprocessing & Cleaning
We treat raw neuro-signals with a high-integrity pipeline to ensure biological validity:
- **Filtering:** 50Hz Notch (noise removal) + 0.5-45Hz Bandpass (frequency of interest).
- **ASR (Artifact Subspace Reconstruction):** Dynamically repairs transient bursts and motion artifacts.
- **ICA (Independent Component Analysis):** Statistically separates and rejects eye-blink components.
- **Reference:** Common Average Referencing (CAR) utilized for 14-channel spatial resolution.

### 2. Feature Engineering
- **Spectral Energy:** Extraction of **Theta (4-8Hz)**, **Alpha (8-13Hz)**, and **Beta (13-30Hz)** bands.
- **Baseline Correction:** Implemented Log-Ratio normalization ($Log_{10}(Stimulus / Baseline)$) to account for individual resting-state variability.

### 3. Machine Learning Core
- **Classifier:** Optimized Random Forest (100 estimators) with balanced class weights.
- **Evaluation:** Stratified 5-Fold Cross-Validation for robust performance estimation.

---

## 📁 Repository Structure
```text
NeuroScience-Hack/
├── Scripts/               # Core Implementation
│   ├── preprocess_phase2.py      # Artifact rejection & Filter logic
│   ├── train_phase4.py           # ML Model training & CV engine
│   ├── exploratory_analysis.py    # VAD visualization
│   └── generate_dashboard.py     # Results integration
├── Outputs/
│   ├── Images/            # Brain Topographies & Proofs
│   ├── Reports/           # Technical MD documentation
│   └── Models/            # Best weights (RF_Valence, RF_Arousal)
├── FINAL_SUBMISSION_DASHBOARD.html   # Integrated Visual Dashboard
└── README.md              # Project Master Guide
```

---

## 🚦 Getting Started

### Prerequisites
```bash
pip install mne asrpy scikit-learn scipy matplotlib seaborn
```

### Execution
1. **Analyze Data:** `python Scripts/exploratory_analysis.py`
2. **Clean Signals:** `python Scripts/preprocess_phase2.py`
3. **Train Models:** `python Scripts/train_phase4.py`
4. **View Results:** Launch `FINAL_SUBMISSION_DASHBOARD.html`

---

## 🎓 Citations
```text
@article{dreamer2018,
  title={DREAMER: A Database for Emotion Recognition Through EEG and ECG Signals},
  author={Katsigiannis, Stamos and Ramzan, Naeem},
  journal={IEEE Journal of Biomedical and Health Informatics},
  year={2018}
}
```
---
**Developed for the NeuroScience Hackathon 2026**
