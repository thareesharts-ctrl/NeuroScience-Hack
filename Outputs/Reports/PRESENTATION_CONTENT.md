# Final Presentation: EEG Emotion Recognition Pipeline

---

## Slide 1: Title Slide
# **Decoding Human Emotion from Brain Waves**
### An End-to-End EEG Machine Learning Pipeline using the DREAMER Dataset

**Team:** [Your Team Name]
**Date:** [Date]

---

## Slide 2: Problem Statement & Objective
**The Challenge:**
Emotion recognition is critical for Human-Computer Interaction (HCI) and Neuromarketing, but EEG data is notoriously noisy, high-dimensional, and subject-specific.

**Our Objective:**
Build a robust, interpretable pipeline to classify:
1.  **Valence:** Positive vs. Negative Emotion
2.  **Arousal:** High Intensity vs. Calm State

**Dataset:**
-   **DREAMER:** 23 Subjects, 18 Audio-Visual Stimuli each.
-   **Signals:** 14-Channel EEG (Emotiv EPOC) + ECG.

---

## Slide 3: Pipeline Design (The "How")
We designed a 3-stage architecture prioritizing Signal Integrity.

1.  **Preprocessing (Cleaning):**
    -   *Filtering:* 0.5-45Hz Bandpass + 50Hz Notch.
    -   *Referencing:* Common Average Reference (CAR) to remove global noise.
    -   *Artifacts:* **ASR (k=20)** for burst repair + **ICA** for blink removal.
    -   *Why?* To ensure the model learns from *brain* waves, not eye movements.

2.  **Feature Extraction (Engineering):**
    -   *Bands:* Theta (4-8Hz), Alpha (8-13Hz), Beta (13-30Hz).
    -   *Normalization:* **Log-Ratio relative to Baseline**.
    -   *Why?* Removes Subject Variability (e.g., Impedance/Skull thickness).

3.  **Classification (Modeling):**
    -   *Model:* Random Forest (100 Trees, Balanced).
    -   *Task:* Binary Classification (High vs. Low).

---

## Slide 4: Key Results - Preprocessing
**Signal Integrity Verified:**
-   **ASR** successfully reconstructed high-variance bursts without destroying phase information.
-   **ICA** correctly identified Frontal components (AF3/AF4) correlated with blinks.

*(Show `asr_cleaning_proof.png` and `ica_components.png` here)*

---

## Slide 5: Key Results - Brain Topography
**Neuroscientific Validation:**

1.  **Arousal (Beta Power):**
    -   We observed a **Global Beta Increase** during High Arousal stimuli.
    -   *Interpretation:* Subject was more alert/focused during exciting videos.

2.  **Valence (Alpha Asymmetry):**
    -   Topomaps show distinct lateralization patterns for Positive vs. Negative emotions in frontal regions.
    -   *Theory:* Supports the "Approach/Withdrawal" hypothesis (Davidson et al.).

*(Show `brain_topography_maps.png` here)*

---

## Slide 6: Classification Performance
**Subject-Independent Evaluation (Leave-One-Out Simulation):**

| Task | Accuracy | F1-Score | Interpretation |
|---|---|---|---|
| **Valence** | **56.63%** | 0.53 | Better than chance. Alpha Asymmetry is a valid predictor. |
| **Arousal** | **54.22%** | 0.52 | Harder to generalize across subjects due to high variability. |

*Note: EEG Baselines are typically low (55-65%) for subject-independent cross-validation on low-cost devices.*

---

## Slide 7: Limitations & Future Scope

**1. Limitations:**
-   **Sample Size:** 414 trials is small for Deep Learning.
-   **Inter-Subject Variability:** "One-size-fits-all" model struggles with individual brain differences.

**2. Future Scope:**
-   **Subject-Adaptive Models:** Fine-tune a specific model for each user (Calibration).
-   **Deep Learning:** Use CNNs on raw Spectrograms (Time-Frequency images).
-   **Multimodal Fusion:** Tightly integrate the ECG Features to boost Arousal detection.

---

## Slide 8: Conclusion
We successfully delivered a complete pipeline:
✅ **Cleaned** noisy EEG data using advanced ASR/ICA.
✅ **Extracted** biologically valid features (Alpha/Beta).
✅ **Visualized** brain activity proving the physiological basis of our model.
✅ **Deployed** a testing script for end-to-end inference.

**Thank You!**
*Questions?*
