# Exploratory Analysis Report

## 1. Emotional Space Visualization (Circumplex Model)

The dataset's emotional "ground truth" was visualized using a 2D Valence-Arousal scatter plot. This plot maps each of the 18 audio-visual stimuli onto the Circumplex Model of Affect.

-   **Visualization:** `arousal_valence_plot.png` (Generated in workspace)
-   **Observations:**
    -   The data points are widely distributed across the emotional space, confirming that the stimuli successfully induce a diverse range of emotions.
    -   **Quadrants Breakdown:**
        -   **High Arousal / High Valence (Top-Right):** Clusters corresponding to "Happy" or "Excited" states.
        -   **High Arousal / Low Valence (Top-Left):** Clusters representing "Fear," "Anger," or "Anxiety."
        -   **Low Arousal / Low Valence (Bottom-Left):** Represents "Sadness," "Boredom," or "Depression."
        -   **Low Arousal / High Valence (Bottom-Right):** Represents "Calm," "Relaxed," or "Peaceful" states.

## 2. Statistical Correlation Analysis

We performed a Pearson correlation analysis to understand the relationships between Valence, Arousal, and Dominance.

**Correlation Matrix Results:**

| | Valence | Arousal | Dominance |
|---|---|---|---|
| **Valence** | 1.000 | -0.026 | -0.116 |
| **Arousal** | -0.026 | 1.000 | **0.693** |
| **Dominance** | -0.116 | **0.693** | 1.000 |

-   **Visualization:** `vad_correlation.png` (Heatmap generated in workspace)

## 3. Key Insights & Interpretation

1.  **Dominance is Highly Correlated with Arousal (+0.69):** 
    -   This is a significant finding. It indicates that in this dataset, participants felt more "in control" or "dominant" when the emotion was high-intensity (e.g., excitement or anger) compared to low-intensity states (e.g., sadness or relaxation). This aligns with psychological theories where active coping is linked to higher arousal.

2.  **Independence of Valence and Arousal (~0.0):**
    -   The correlation between Valence and Arousal is near zero (-0.026). This effectively validates the **Circumplex Model's** core assumption: that Valence (positivity) and Arousal (intensity) are orthogonal (independent) dimensions. A stimulus can be high intensity/positive (Joy) or high intensity/negative (Fear) without one predicting the other.

3.  **Stimulus Trends:**
    -   The `vad_bar_diagram.png` shows distinct varying profiles for each of the 18 stimuli, ensuring that the machine learning models have distinct classes to learn from, rather than a homogeneous dataset.

**Conclusion:** The Exploratory Data Analysis confirms the `DREAMER` dataset is well-structured for emotion recognition tasks, providing a balanced coverage of the emotional spectrum with clear, interpretable dimensions.
