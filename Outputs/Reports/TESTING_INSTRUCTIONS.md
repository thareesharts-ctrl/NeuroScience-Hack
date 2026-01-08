# How to Test the Entire Model

We have successfully trained the Emotion Recognition model and set up a testing pipeline.
The project structure has been organized for clarity.

## Project Structure
- `Data/Raw`: Contains `DREAMER.mat`
- `Data/Processed`: Contains intermediate `.npy` feature files.
- `Scripts`: Contains all Python source code.
- `Outputs`: Contains `Images`, `Reports`, and saved `Models`.

## Running the Test Pipeline

To run the test scripts, you should execute them from the project root using the `python` command.

```bash
python Scripts/test_pipeline.py
```

### What does this script do?
1.  **Loads Raw Data:** It randomly selects a trial from `Data/Raw/DREAMER.mat`.
2.  **Preprocesses:** It applies filtering in real-time.
3.  **Feature Extraction:** It computes the PSD features.
4.  **Prediction:** It loads the models from `Outputs/Models/`.
5.  **Evaluation:** It compares the Predicted emotion against the True subject rating.

### Example Output
```text
========================================
       PREDICTION REPORT
========================================
Valence Prediction: HIGH (>3) (Confidence: 0.70)
True Valence:       HIGH (4)
Result:             CORRECT
...
========================================
```
