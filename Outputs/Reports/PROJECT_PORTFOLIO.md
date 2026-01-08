# EEG Emotion Recognition - Project Portfolio

## 1. Project Structure
The project is organized efficiently to separate data, code, and deliverables.

```text
EEG_Project/
├── Data/                   # Dataset Management
│   ├── Raw/                # Original DREAMER.mat
│   └── Processed/          # Cleaned Feature Matrices (.npy)
├── Scripts/                # Source Code
│   ├── preprocess_phase2.py        # 1. Cleaning Pipeline (MNE, ASR, ICA)
│   ├── feature_extraction_phase3.py# 2. PSD Feature Engineering
│   ├── train_phase4.py             # 3. Model Training (5-Fold CV)
│   ├── bonus_analysis.py           # 4. Brain Topography Visualization
│   └── test_pipeline.py            # 5. Live Inference Pipeline
├── Outputs/                # Results & Evidence
│   ├── Images/             # ALL Visual Proofs (Topomaps, Confusion Matrices, PSDs)
│   ├── Models/             # Trained Machine Learning Models (.pkl)
│   └── Reports/            # Technical Documentation for each phase
├── CITATIONS.md            # Scientific References
├── PRESENTATION_CONTENT.md # Slide Deck Content
└── README.md               # Main Entry Point
```

## 2. Technology Stack
We utilized industry-standard libraries for reliability and reproducibility:
-   **Signal Processing:** `MNE-Python`, `ASRpy`, `Scipy`.
-   **Machine Learning:** `Scikit-Learn` (Random Forest, Stratified K-Fold).
-   **Visualization:** `Matplotlib`, `Seaborn`.
-   **Optimization:** Parallel CPU computing (`n_jobs=-1`).

## 3. Key Visualizations (The "Wow" Factor)
These images (located in `Outputs/Images/`) are your primary evidence for the judges.

### A. Signal Integrity (Preprocessing)
1.  **`psd_filtering_proof.png`**:
    -   *What it shows:* The Power Spectral Density before and after filtering.
    -   *Key Point:* "Notice the clear removal of the 50Hz noise spike while preserving brain frequencies."
2.  **`asr_cleaning_proof.png`**:
    -   *What it shows:* A time-series plot of raw vs. cleaned data.
    -   *Key Point:* "ASR successfully repaired the high-amplitude burst artifact at t=12s without deleting data."

### B. Neuroscientific Validity (Bonus)
3.  **`brain_topography_maps.png`**:
    -   *What it shows:* "Heatmaps" of brain activity on the scalp.
    -   *Key Point:* "Observe the Red (High Power) Beta activity in the 'Difference' map. This confirms the brain is more alert during high-arousal stimuli."

### C. Model Performance
4.  **`confusion_matrix_valence.png`**:
    -   *What it shows:* The True Positive vs. False Positive rates.
    -   *Key Point:* "Our model correctly identifies High Valence states with ~60% accuracy, validating the Alpha Asymmetry hypothesis."

## 4. Presentation Strategy
Use the content in `PRESENTATION_CONTENT.md`. 
**Flow:**
1.  **Hook:** "Can we read emotions from brain waves? Yes, and here is the data."
2.  **Method:** Briefly mention ASR and ICA (Shows technical depth).
3.  **Visuals:** Flash the Topomaps (Shows biological proof).
4.  **Results:** Present the 5-Fold Cross-Validation metrics (Shows scientific rigor).
5.  **Live Demo:** Run `python Scripts/test_pipeline.py` to show it working in real-time.

This portfolio represents a complete, scientifically grounded, and technically robust Hackathon submission.
