import scipy.io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def perform_exploratory_analysis(file_path):
    print("Loading dataset...")
    data = scipy.io.loadmat(file_path)
    dreamer = data['DREAMER'][0, 0]
    subjects_data = dreamer['Data']
    num_subjects = subjects_data.shape[1]
    num_stimuli = 18
    
    all_v = []
    all_a = []
    all_d = []
    subject_ids = []
    stimuli_ids = []
    
    for s in range(num_subjects):
        subj = subjects_data[0, s]
        v = subj['ScoreValence'][0, 0][:, 0]
        a = subj['ScoreArousal'][0, 0][:, 0]
        d = subj['ScoreDominance'][0, 0][:, 0]
        
        all_v.extend(v)
        all_a.extend(a)
        all_d.extend(d)
        subject_ids.extend([s + 1] * num_stimuli)
        stimuli_ids.extend(list(range(1, num_stimuli + 1)))
        
    df = pd.DataFrame({
        'Subject': subject_ids,
        'Stimulus': stimuli_ids,
        'Valence': all_v,
        'Arousal': all_a,
        'Dominance': all_d
    })
    
    # 1. 2D Arousal-Valence Plot (Circumplex Model Visualization)
    plt.figure(figsize=(10, 10))
    # Use different colors for different stimuli to see clusters
    scatter = sns.scatterplot(data=df, x='Valence', y='Arousal', hue='Stimulus', palette='viridis', alpha=0.7, s=60)
    
    # Add Quadrant lines (assuming range 1-5, mid is 3)
    plt.axhline(y=3, color='gray', linestyle='--', linewidth=1)
    plt.axvline(x=3, color='gray', linestyle='--', linewidth=1)
    
    # Annotate Quadrants
    plt.text(4.5, 4.5, 'Happy/Excited\n(HV, HA)', ha='center')
    plt.text(1.5, 4.5, 'Angry/Fearful\n(LV, HA)', ha='center')
    plt.text(1.5, 1.5, 'Sad/Bored\n(LV, LA)', ha='center')
    plt.text(4.5, 1.5, 'Relaxed/Calm\n(HV, LA)', ha='center')
    
    plt.title('2D Arousal-Valence Emotional Space (Circumplex Model)')
    plt.xlabel('Valence (Negative -> Positive)')
    plt.ylabel('Arousal (Calm -> Excited)')
    plt.xlim(0.5, 5.5)
    plt.ylim(0.5, 5.5)
    plt.grid(True, linestyle=':', alpha=0.5)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title='Stimulus ID')
    plt.tight_layout()
    plt.savefig('arousal_valence_plot.png')
    plt.close()
    
    # 2. Multiple Bar Diagram for Arousal, Valence and Dominance
    # Average ratings per stimulus
    avg_ratings = df.groupby('Stimulus')[['Valence', 'Arousal', 'Dominance']].mean().reset_index()
    melted_avg = avg_ratings.melt(id_vars='Stimulus', var_name='Dimension', value_name='Average Rating')
    
    plt.figure(figsize=(14, 7))
    sns.barplot(data=melted_avg, x='Stimulus', y='Average Rating', hue='Dimension', palette='muted')
    plt.title('Average VAD Ratings Across Stimuli')
    plt.xlabel('Stimulus ID')
    plt.ylabel('Average Rating (1-5)')
    plt.ylim(1, 5)
    plt.legend(title='Emotional Dimension')
    plt.savefig('vad_bar_diagram.png')
    plt.close()
    
    # 3. Correlation Analysis
    corr_matrix = df[['Valence', 'Arousal', 'Dominance']].corr()
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", vmin=-1, vmax=1)
    plt.title('Correlation Analysis of VAD Dimensions')
    plt.savefig('vad_correlation.png')
    plt.close()
    
    # Print statistics for interpretation
    # Save statistics for interpretation
    with open('stats.txt', 'w') as f:
        f.write("Descriptive Statistics:\n")
        f.write(df[['Valence', 'Arousal', 'Dominance']].describe().to_string())
        f.write("\n\nCorrelation Matrix:\n")
        f.write(corr_matrix.to_string())
    
    print("\nAnalysis complete. Results in stats.txt. Plots saved.")
    
    print("\nAnalysis complete. Plots saved as 'arousal_valence_plot.png', 'vad_bar_diagram.png', and 'vad_correlation.png'.")

if __name__ == "__main__":
    perform_exploratory_analysis(r'c:\Users\ASUS\OneDrive\Desktop\EEG\DREAMER.mat')
