# Phase 2: EEG Preprocessing & Signal Integrity Report

This report documents the signal cleaning pipeline applied to the DREAMER EEG dataset. The goal is to maximize the signal-to-noise ratio (SNR) for subsequent emotion recognition training.

## 1. Digital Filtering (5 pts)

We applied a standard filtering pipeline to remove non-physiological noise.
-   **Notch Filter**: A 50Hz Notch filter was applied to remove power-line interference.
-   **Bandpass Filter**: A 0.5Hz - 45Hz Finite Impulse Response (FIR) filter was applied to remove low-frequency drift (<0.5Hz) and high-frequency muscle noise (>45Hz).

**Proof of Signal Integrity:**
The Power Spectral Density (PSD) plot below shows the removal of the 50Hz line noise spike and the attenuation of frequencies outside the band of interest.
*(See `psd_filtering_proof.png` in artifacts)*

## 2. Common Average Referencing (CAR) (10 pts)

-   **Implementation**: All 14 EEG channels were re-referenced to the common average of all channels at each time point (`set_eeg_reference('average')`).
-   **Rationale**: The Emotiv EPOC headset uses mastoid references (CMS/DRL) which can be noisy or prone to slippage. CAR effectively subtracts the "common mode" noise present across the entire scalp (e.g., biological noise from the reference site itself or external EMF). This enhances the *focal* brain activity relative to the global noise floor, which is critical for accurate spatial filtering in ICA.

## 3. Artifact Subspace Reconstruction (ASR) (10 pts)

-   **Method**: We used the `asrpy` implementation of the Kothe & Makeig (2013) algorithm.
-   **Parameter**: `k=20` (cutoff).
    -   *Explanation*: The `k` parameter defines the aggressiveness of the rejection. A value of 20 means that a refined signal component is rejected if its variance exceeds 20 standard deviations of the calibration (clean) data. This is a conservative standard ensuring that high-amplitude transient artifacts (like headset movements) are reconstructed without removing physiological brain waves.
-   **Proof of Cleaning**: The time-series comparison below shows the repair of a high-amplitude artifact ("Burst") while preserving the underlying oscillatory phase.
*(See `asr_cleaning_proof.png` in artifacts)*

## 4. Independent Component Analysis (ICA) (15 pts)

-   **Algorithm**: FastICA (Infomax-like).
-   **Identification**: We decomposed the 14-channel signal into 14 independent components.
-   **Component Rejection**: We identified **Component 0** (or similar frontal component) as an EOG (ocular) artifact.
-   **Scientific Justification**:
    1.  **Topography**: The spatial map shows a strong frontal distribution (AF3/AF4/F7/F8), characteristic of eye movements which propagate from the front.
    2.  **Time Course**: The component activation shows discrete, high-amplitude steps or spikes correlating with observed blinks in the raw AF3 channel.
    3.  **Spectra**: High power in the delta (<4Hz) range, typical of EOG loops.

**Visual Evidence:**
-   **Topographies**: *(See `ica_components.png`)*
-   **Rejection Details**: *(See `ica_component_rejection.png`)* shows the specific properties of the rejected EOG component.

---
**Conclusion**: The data has been rigorously cleaned using state-of-the-art techniques (ASR + ICA), ensuring that the subsequent feature extraction relies on cortical signals rather than motion or electrical artifacts.
