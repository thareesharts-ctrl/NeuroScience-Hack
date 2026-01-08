import numpy as np
import mne
import matplotlib.pyplot as plt

def generate_topomaps():
    print("Loading Phase 3 Features and Labels...")
    X = np.load('X_features_phase3.npy') # Shape (414, 42)
    y_a = np.load('y_arousal_phase3.npy')
    
    # Define Emotiv Channels
    ch_names = ['AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1', 'O2', 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4']
    sfreq = 128
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types='eeg')
    montage = mne.channels.make_standard_montage('standard_1020')
    info.set_montage(montage)
    
    # Split into High and Low Arousal
    threshold = 3.0
    high_idx = np.where(y_a > threshold)[0]
    low_idx = np.where(y_a <= threshold)[0]
    
    print(f"High Arousal Samples: {len(high_idx)}")
    print(f"Low Arousal Samples: {len(low_idx)}")
    
    # Compute Average Feature Vector for each class
    # Features are stored as: Ch1_Theta, Ch1_Alpha, Ch1_Beta, Ch2_Theta...
    avg_feat_high = np.mean(X[high_idx], axis=0)
    avg_feat_low = np.mean(X[low_idx], axis=0)
    
    # Reshape to (14, 3) -> (Channels, Bands)
    # The extraction loop was: for ch in range(14): extend([theta, alpha, beta])
    # So we reshape to (14, 3)
    map_high = avg_feat_high.reshape(14, 3)
    map_low = avg_feat_low.reshape(14, 3)
    map_diff = map_high - map_low # Difference (High - Low)
    
    bands = ['Theta (4-8Hz)', 'Alpha (8-13Hz)', 'Beta (13-30Hz)']
    
    # Visualization
    # We will plot 3 rows: High Arousal, Low Arousal, Difference
    # But for the bonus constraint "Visualize band power", let's focus on the DIFFERENCE or just High Arousal patterns.
    # To make it interpretable, comparing High vs Low is best.
    
    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    
    # Row 1: Low Arousal (Calm)
    # Row 2: High Arousal (Excited)
    # Row 3: Difference (Excited - Calm)
    
    rows = ['Low Arousal\n(Calm)', 'High Arousal\n(Excited)', 'Difference\n(High - Low)']
    data_sources = [map_low, map_high, map_diff]
    
    # Find min/max for colormap scaling per band (column) to make comparison valid
    for band_idx in range(3):
        # Global min/max for this band across High/Low (not diff)
        vmin = min(map_low[:, band_idx].min(), map_high[:, band_idx].min())
        vmax = max(map_low[:, band_idx].max(), map_high[:, band_idx].max())
        
        # Plot Low
        cnorm = mne.viz.plot_topomap(map_low[:, band_idx], info, axes=axes[0, band_idx], show=False, cmap='RdBu_r', vlim=(vmin, vmax),contours=4)
        
        # Plot High
        mne.viz.plot_topomap(map_high[:, band_idx], info, axes=axes[1, band_idx], show=False, cmap='RdBu_r', vlim=(vmin, vmax),contours=4)
        
        # Plot Diff (Center zero)
        dmax = np.max(np.abs(map_diff[:, band_idx]))
        mne.viz.plot_topomap(map_diff[:, band_idx], info, axes=axes[2, band_idx], show=False, cmap='RdBu_r', vlim=(-dmax, dmax),contours=4)
        
        # Titles
        if band_idx == 0:
            axes[0, band_idx].set_ylabel(rows[0], size='large')
            axes[1, band_idx].set_ylabel(rows[1], size='large')
            axes[2, band_idx].set_ylabel(rows[2], size='large')
            
        axes[0, band_idx].set_title(bands[band_idx])


    # Add colorbars is tricky with subplots in MNE, we'll skip complex colorbars and rely on current visual contrast
    # Or add a global title
    plt.suptitle("Brain Topography: Band Power Distribution (High vs Low Arousal)\nRed = Higher Power relative to Baseline", fontsize=16)
    plt.tight_layout()
    plt.savefig('brain_topography_maps.png')
    plt.close()
    print("Saved 'brain_topography_maps.png'")
    
    # Also generate a simpler one for just Alpha Asymmetry (Valence)
    # Valence: High (Positive) vs Low (Negative)
    # Theory: Right Frontal Activity > Left Frontal for Negative emotions.
    # Alpha is inverse to activity. So Negative = Lower Alpha Right, Higher Alpha Left. 
    # Let's check this trend.
    
    y_v = np.load('y_valence_phase3.npy')
    pos_idx = np.where(y_v > 3.0)[0]
    neg_idx = np.where(y_v <= 3.0)[0]
    
    avg_feat_pos = np.mean(X[pos_idx], axis=0).reshape(14, 3)
    avg_feat_neg = np.mean(X[neg_idx], axis=0).reshape(14, 3)
    
    # Alpha is index 1
    alpha_pos = avg_feat_pos[:, 1]
    alpha_neg = avg_feat_neg[:, 1]
    
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    vmin = min(alpha_pos.min(), alpha_neg.min())
    vmax = max(alpha_pos.max(), alpha_neg.max())
    
    mne.viz.plot_topomap(alpha_neg, info, axes=ax[0], show=False, cmap='viridis', vlim=(vmin, vmax))
    ax[0].set_title('Negative Valence (Alpha)')
    
    mne.viz.plot_topomap(alpha_pos, info, axes=ax[1], show=False, cmap='viridis', vlim=(vmin, vmax))
    ax[1].set_title('Positive Valence (Alpha)')
    
    diff = alpha_pos - alpha_neg
    dmax = np.max(np.abs(diff))
    mne.viz.plot_topomap(diff, info, axes=ax[2], show=False, cmap='RdBu_r', vlim=(-dmax, dmax))
    ax[2].set_title('Diff (Pos - Neg)')
    
    plt.suptitle("Alpha Band Topography (Valence Analysis)")
    plt.tight_layout()
    plt.savefig('alpha_valence_topography.png')
    plt.close()
    print("Saved 'alpha_valence_topography.png'")

if __name__ == "__main__":
    generate_topomaps()
