# Phase 3: Feature Extraction & Signal-Level Reasoning Report

This report details the feature extraction methodology used to transform the raw EEG signals into a machine-learning-ready format, specifically highlighting the "Signal-Level Reasoning" for using baseline correction.

## 1. Feature Extraction Methodology

We extracted band-specific **Power Spectral Density (PSD)** features, consistent with the literature on emotion recognition.

-   **Frequency Bands:**
    -   **Theta (4-8 Hz):** Associated with memory retrieval and emotional processing.
    -   **Alpha (8-13 Hz):** Inversely related to cortical activation (relaxation). Alpha asymmetry is a key indicator of valence.
    -   **Beta (13-30 Hz):** Associated with active thinking, focus, and alertness (arousal).

-   **Algorithm:** Welch's method (Overlap 50%, Window = 2 sec) was used to compute the PSD for robust spectral estimation.

## 2. Baseline and Trial Segmentation (The "Why" and "How")

The `DREAMER` dataset recording protocol includes:
1.  **Baseline Segment (~60s):** Recorded while the subject is in a neutral resting state *before* watching the video.
2.  **Stimulus Segment (~60s-390s):** Recorded while the subject is watching the emotional elicitation video.

**Signal-Level Reasoning:**
Raw EEG power varies significantly between subjects due to skull thickness, hair type, and impedance differences. It also varies over time due to fatigue or circadian rhythm.
*   **Without Correction:** A model might learn "Subject 1 has high Alpha" rather than "Subject 1 is Happy."
*   **With Correction:** We calculate the change in power triggered by the stimulus relative to the neutral baseline.
    *   **Formula:** $Feature = \log_{10}(\frac{Power_{Stimulus}}{Power_{Baseline}})$
    *   This "log ratio" (dB) represents the *event-related desynchronization/synchronization (ERD/ERS)*, which is the true physiological signature of the emotion.

## 3. Signal-Level Analysis Summary

The plot below visualizes this reasoning. It compares the average PSD of the **Baseline (Rest)** vs. the **Stimulus (Audio-Visual)** for Subject 1 at the frontal electrode AF3.

*(See `baseline_vs_stimulus_psd.png` in artifacts)*

**Interpretation of the Plot:**
-   **Alpha Suppression:** Note the difference in the Alpha band (8-13 Hz). A decrease in Alpha power during the stimulus (blue line lower than gray dash) indicates increased cortical activation (processing the video).
-   **Beta Increase:** An increase in Beta power (13-30 Hz) typically signifies higher arousal or alertness during the video compared to the resting state.

## 4. Final Feature Matrix

The final dataset for the next phase contains:
-   **Shape:** (414 samples, 42 features)
    -   414 = 23 Subjects $\times$ 18 Trials.
    -   42 = 14 Channels $\times$ 3 Bands (Theta, Alpha, Beta).
-   **Format:** `X_features_phase3.npy`, `y_valence_phase3.npy`, `y_arousal_phase3.npy`.

This structured feature set captures the *relative* changes in brain state, providing a robust input for determining emotional valence and arousal.
