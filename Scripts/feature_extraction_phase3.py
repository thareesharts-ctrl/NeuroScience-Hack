import scipy.io
import numpy as np
from scipy.signal import welch
import matplotlib.pyplot as plt
import os

def extract_features_phase3(data_path):
    print("Loading DREAMER dataset...")
    data = scipy.io.loadmat(data_path)
    dreamer = data['DREAMER'][0, 0]
    subjects_data = dreamer['Data']
    num_subjects = subjects_data.shape[1]
    num_trials = 18
    eeg_fs = 128
    
    # Frequency Bands of Interest
    # Theta (4-8 Hz), Alpha (8-13 Hz), Beta (13-30 Hz)
    bands = {
        'Theta': (4, 8),
        'Alpha': (8, 13),
        'Beta': (13, 30)
    }
    
    X_features = []
    y_valence = []
    y_arousal = []
    
    # For visualization (Accumulate PSDs for first subject)
    vis_baseline_psds = [] # list of arrays
    vis_stimuli_psds = []  # list of arrays
    vis_freqs = None
    
    print("Extracting features (Theta, Alpha, Beta) with Baseline Correction...")
    
    for s in range(num_subjects):
        print(f"Processing Subject {s+1}/{num_subjects}")
        subj = subjects_data[0, s]
        
        # Labels
        v_labels = subj['ScoreValence'][0, 0][:, 0]
        a_labels = subj['ScoreArousal'][0, 0][:, 0]
        
        # EEG Data
        eeg_struct = subj['EEG'][0, 0]
        baseline_data = eeg_struct['baseline'][0, 0] # (18, 1) -> (samples, 14)
        stimuli_data = eeg_struct['stimuli'][0, 0]   # (18, 1) -> (samples, 14)
        
        for t in range(num_trials):
            # Get data for this trial
            trial_bl = baseline_data[t, 0]
            trial_st = stimuli_data[t, 0]
            
            trial_feats = []
            
            # For each channel
            for ch in range(14):
                # Compute PSD
                fb, psd_bl = welch(trial_bl[:, ch], fs=eeg_fs, nperseg=128*2)
                fs, psd_st = welch(trial_st[:, ch], fs=eeg_fs, nperseg=128*2)
                
                # Store for visualization (Subject 1 only, all trials)
                if s == 0 and ch == 0: # AF3 channel
                    vis_baseline_psds.append(psd_bl)
                    vis_stimuli_psds.append(psd_st)
                    vis_freqs = fb
                
                # Extract Power in Bands
                ch_feats = []
                for band_name, (low, high) in bands.items():
                    # Mean power in band
                    idx_b = (fb >= low) & (fb < high)
                    idx_s = (fs >= low) & (fs < high)
                    
                    pow_bl = np.mean(psd_bl[idx_b])
                    pow_st = np.mean(psd_st[idx_s])
                    
                    # Baseline Correction: Log Ratio (dB change)
                    # Reasoning: This removes subject variability and resting state noise.
                    feat = np.log10(pow_st / pow_bl) if pow_bl > 0 else 0
                    ch_feats.append(feat)
                
                trial_feats.extend(ch_feats)
            
            X_features.append(trial_feats)
            y_valence.append(v_labels[t])
            y_arousal.append(a_labels[t])

    X_features = np.array(X_features)
    y_valence = np.array(y_valence)
    y_arousal = np.array(y_arousal)
    
    # Save features
    np.save('X_features_phase3.npy', X_features)
    np.save('y_valence_phase3.npy', y_valence)
    np.save('y_arousal_phase3.npy', y_arousal)
    
    # Generate Visualization: Baseline vs Stimulus PSD
    print("Generating PSD Comparison Plot...")
    avg_psd_bl = np.mean(vis_baseline_psds, axis=0)
    avg_psd_st = np.mean(vis_stimuli_psds, axis=0)
    
    plt.figure(figsize=(10, 6))
    plt.plot(vis_freqs, 10 * np.log10(avg_psd_bl), label='Baseline (Rest)', color='gray', linestyle='--')
    plt.plot(vis_freqs, 10 * np.log10(avg_psd_st), label='Stimulus (Audio-Visual)', color='blue')
    
    # Highlight bands
    colors = {'Theta': 'green', 'Alpha': 'orange', 'Beta': 'red'}
    for band, (l, h) in bands.items():
        plt.axvspan(l, h, alpha=0.1, color=colors[band], label=f'{band} Band')
        
    plt.title('Signal-Level Reasoning: Baseline vs Stimulus PSD (Subject 1, AF3)')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Power Spectral Density (dB/Hz)')
    plt.xlim(1, 40)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('baseline_vs_stimulus_psd.png')
    plt.close()
    
    print(f"Extraction Complete. Feature matrix shape: {X_features.shape}")
    print("Saved 'X_features_phase3.npy' and 'baseline_vs_stimulus_psd.png'")

if __name__ == "__main__":
    extract_features_phase3(r'c:\Users\ASUS\OneDrive\Desktop\EEG\DREAMER.mat')
