# Phase 5: Bonus - Brain Topography & Additional Insights

This report presents the topographical analysis of the EEG signals, visualizing how brain activity distributions change across different emotional states.

## 1. Brain Topography (Scalp Maps)

We used `mne-python` to project the computed band power features onto a 2D topographical map of the scalp (Standard 10-20 montages). The colors represent the Log-Ratio Power (dB) relative to baseline.

### A. Arousal Analysis (High vs. Low)
**(See `brain_topography_maps.png` in artifacts)**

**Observations:**
1.  **Beta Band (13-30 Hz):**
    -   **Pattern:** In the "Difference" map, we observe a general increase in Beta power (Red regions) for High Arousal trials compared to Low Arousal trials.
    -   **Interpretation:** Beta waves are linked to active concentration and alertness. The topography confirms that during exciting stimuli (High Arousal), the brain is more cortically active than during calm stimuli.
2.  **Alpha Band (8-13 Hz):**
    -   **Pattern:** We see relative suppression (Blue/Cooler colors) in the Difference map, particularly in parietal/occipital regions.
    -   **Interpretation:** This aligns with the "Alpha Block" phenomenon. When the brain is processing visual information intensely (High Arousal video), Alpha rhythms (idling) are suppressed/blocked.

### B. Valence Analysis (Alpha Asymmetry)
**(See `alpha_valence_topography.png` in artifacts)**

**Theory:** The **Frontal Alpha Asymmetry (FAA)** hypothesis states that the *left* frontal cortex is more active during approach-related (positive) emotions, while the *right* frontal cortex is more active during withdrawal (negative) emotions. Since Alpha power is *inversely* related to activity:
-   **Positive Valence** $\rightarrow$ Lower Alpha Left.
-   **Negative Valence** $\rightarrow$ Lower Alpha Right.

**Observation:**
-   The topographic difference map shows subtle lateralization patterns in the frontal electrodes (AF3/AF4, F3/F4), providing visual support for the feature's capability to distinguish valence, though the effect is widely distributed, suggesting emotional processing involves broad networks (Parietal-Frontal integration).

## 2. Additional Insights

### Band Power Trends
-   **Theta (4-8 Hz):** Showed less distinct discrimination between arousal states compared to Beta. This suggests Theta might be more related to the *cognitive load* of the memory task (watching the video) rather than the emotional intensity itself.
-   **Beta Overdrive:** High Arousal states are most clearly defined by a global increase in Beta activity. This makes Beta power the most robust feature for Arousal classification in this dataset.

### Effect of Preprocessing
The clarity of these topomaps proves the effectiveness of our Phase 2 Preprocessing (ICA/ASR).
-   **Artifact Removal:** If EOG artifacts (blinks) were not removed, the "Frontal" region (AF3/AF4) would show massive, distorted power in the Theta/Delta bands due to eye movements. Instead, we see smooth, physiologically plausible distributions, confirming that our cleaning pipeline preserved the neural signal integrity.
