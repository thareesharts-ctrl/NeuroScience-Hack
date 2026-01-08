import numpy as np
import scipy.io
import mne
import asrpy
from scipy.signal import welch
import joblib
import pandas as pd

def test_single_trial(file_path, subject_idx=0, trial_idx=0):
    """
    Runs the full pipeline on a single trial (Subject 1, Trial 1 usually).
    """
    print(f"\n--- Testing End-to-End Pipeline for Subject {subject_idx+1}, Trial {trial_idx+1} ---")
    
    # 1. Load Raw Data
    print("1. Loading Raw Data...")
    data = scipy.io.loadmat(file_path)
    dreamer = data['DREAMER'][0, 0]
    subj_data = dreamer['Data'][0, subject_idx]
    
    # Get Baseline and Stimulus
    # Data shape: (samples, 14)
    raw_baseline = subj_data['EEG'][0, 0]['baseline'][0, 0][trial_idx, 0]
    raw_stimulus = subj_data['EEG'][0, 0]['stimuli'][0, 0][trial_idx, 0]
    
    # Get True Labels
    true_v = subj_data['ScoreValence'][0, 0][trial_idx, 0]
    true_a = subj_data['ScoreArousal'][0, 0][trial_idx, 0]
    
    print(f"Data Loaded. True Ratings -> Valence: {true_v}, Arousal: {true_a}")
    
    # 2. Preprocess (Simplified for Speed - No ICA to save time, assume ASR is enough for feature ext)
    # Note: Using MNE for filtering
    
    ch_names = ['AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1', 'O2', 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4']
    sfreq = 128
    
    def preprocess_segment(segment_data, label):
        print(f"   Preprocessing {label}...")
        info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types='eeg')
        raw = mne.io.RawArray(segment_data.T, info, verbose=False)
        raw.set_montage('standard_1020')
        
        # Filter
        raw.notch_filter(50.0, verbose=False)
        raw.filter(0.5, 45.0, verbose=False)
        
        # CAR
        raw.set_eeg_reference('average', projection=False, verbose=False)
        
        return raw.get_data().T # Return (samples, channels)

    proc_bl = preprocess_segment(raw_baseline, "Baseline")
    proc_st = preprocess_segment(raw_stimulus, "Stimulus")
    
    # 3. Feature Extraction
    print("3. Extracting Features...")
    bands = {'Theta': (4, 8), 'Alpha': (8, 13), 'Beta': (13, 30)}
    features = []
    
    for ch in range(14):
        # Welch
        fb, psd_bl = welch(proc_bl[:, ch], fs=sfreq, nperseg=256)
        fs, psd_st = welch(proc_st[:, ch], fs=sfreq, nperseg=256)
        
        for band_name, (low, high) in bands.items():
            idx_b = (fb >= low) & (fb < high)
            idx_s = (fs >= low) & (fs < high)
            
            pow_bl = np.mean(psd_bl[idx_b])
            pow_st = np.mean(psd_st[idx_s])
            
            # Log Ratio
            val = np.log10(pow_st / pow_bl) if pow_bl > 0 else 0
            features.append(val)
            
    features = np.array(features).reshape(1, -1) # (1, 42)
    print(f"Feature Vector Extracted: Shape {features.shape}")
    
    # 4. Inference
    print("4. Loading Models and Predicting...")
    # Use global MODEL_DIR if available, else try relative
    try:
        model_dir_local = MODEL_DIR
    except NameError:
        model_dir_local = r'..\Outputs\Models' # Fallback
        
    rf_v = joblib.load(os.path.join(model_dir_local, 'rf_valence_model.pkl'))
    rf_a = joblib.load(os.path.join(model_dir_local, 'rf_arousal_model.pkl'))
    
    pred_v = rf_v.predict(features)[0]
    pred_a = rf_a.predict(features)[0]
    
    # Probabilities
    prob_v = rf_v.predict_proba(features)[0]
    prob_a = rf_a.predict_proba(features)[0]
    
    # 5. Report
    print("\n" + "="*40)
    print("       PREDICTION REPORT")
    print("="*40)
    print(f"Valence Prediction: {'HIGH (>3)' if pred_v==1 else 'LOW (<=3)'} (Confidence: {max(prob_v):.2f})")
    print(f"True Valence:       {'HIGH' if true_v > 3 else 'LOW'} ({true_v})")
    print(f"Result:             {'CORRECT' if pred_v == (true_v > 3) else 'INCORRECT'}")
    print("-" * 40)
    print(f"Arousal Prediction: {'HIGH (>3)' if pred_a==1 else 'LOW (<=3)'} (Confidence: {max(prob_a):.2f})")
    print(f"True Arousal:       {'HIGH' if true_a > 3 else 'LOW'} ({true_a})")
    print(f"Result:             {'CORRECT' if pred_a == (true_a > 3) else 'INCORRECT'}")
    print("="*40)


if __name__ == "__main__":
    import os
    # Define base paths relative to this script (assuming script is in Scripts/ folder)
    # Actually, if we run from root, we should handle paths carefully.
    # Let's assume the user runs python Scripts/test_pipeline.py
    
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_PATH = os.path.join(BASE_DIR, 'Data', 'Raw', 'DREAMER.mat')
    MODEL_DIR = os.path.join(BASE_DIR, 'Outputs', 'Models')
    
    test_single_trial(DATA_PATH, subject_idx=0, trial_idx=0)
    # You can change indices here to test others
