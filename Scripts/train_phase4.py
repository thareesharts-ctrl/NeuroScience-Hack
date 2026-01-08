import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix

def train_phase4():
    print("Loading Phase 3 Features...")
    import os
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_PROC = os.path.join(BASE_DIR, 'Data', 'Processed')
    
    X = np.load(os.path.join(DATA_PROC, 'X_features_phase3.npy'))
    y_v_raw = np.load(os.path.join(DATA_PROC, 'y_valence_phase3.npy'))
    y_a_raw = np.load(os.path.join(DATA_PROC, 'y_arousal_phase3.npy'))
    
    print(f"Data Shape: X={X.shape}, y_v={y_v_raw.shape}, y_a={y_a_raw.shape}")
    
    # ---------------------------------------------------------
    # 1. Label Processing & Class Distribution Analysis
    # ---------------------------------------------------------
    # Thresholding at 3.0 (Midpoint of 1-5 scale)
    # Rationale: 3 is "Neutral". We treat >3 as "High" and <=3 as "Low".
    # This is a standard approach in VAD research to split the emotional space.
    threshold = 3.0
    y_v_bin = (y_v_raw > threshold).astype(int)
    y_a_bin = (y_a_raw > threshold).astype(int)
    
    # Calculate Counts
    v_counts = np.bincount(y_v_bin)
    a_counts = np.bincount(y_a_bin)
    
    print("\nClass Distribution:")
    print(f"Valence (Low=0, High=1): {v_counts}")
    print(f"Arousal (Low=0, High=1): {a_counts}")
    
    # Visualization: Class Distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Valence Plot
    sns.barplot(x=['Low (\u2264 3)', 'High (> 3)'], y=v_counts, ax=axes[0], palette='Blues')
    axes[0].set_title(f'Valence Class Distribution\n(Imbalance Ratio: {v_counts[0]/v_counts[1]:.2f}:1)')
    axes[0].set_ylabel('Number of Trials')
    for i, v in enumerate(v_counts):
        axes[0].text(i, v + 5, str(v), ha='center', fontweight='bold')
        
    # Arousal Plot
    sns.barplot(x=['Low (\u2264 3)', 'High (> 3)'], y=a_counts, ax=axes[1], palette='Reds')
    axes[1].set_title(f'Arousal Class Distribution\n(Imbalance Ratio: {a_counts[1]/a_counts[0]:.2f}:1)') # Note: usually High is majority or minority, will check ratio
    axes[1].set_ylabel('Number of Trials')
    for i, v in enumerate(a_counts):
        axes[1].text(i, v + 5, str(v), ha='center', fontweight='bold')
        
    plt.tight_layout()
    plt.savefig('class_distribution.png')
    plt.close()
    
    # ---------------------------------------------------------
    # 2. Classification (Valence) - Stratified K-Fold CV
    # ---------------------------------------------------------
    print("\n--- Training Valence Model (5-Fold CV) ---")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # Optimized Random Forest: n_jobs=-1 uses all CPU cores for scalability
    clf_v = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', n_jobs=-1)
    
    acc_scores_v = []
    f1_scores_v = []
    
    # We will accumulate predictions for a simplified confusion matrix (conceptually LOSO style aggregation)
    # But for rigorous reporting, we report mean +/- std
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y_v_bin)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y_v_bin[train_idx], y_v_bin[test_idx]
        
        clf_v.fit(X_train, y_train)
        y_pred = clf_v.predict(X_test)
        
        acc_scores_v.append(accuracy_score(y_test, y_pred))
        f1_scores_v.append(f1_score(y_test, y_pred, average='weighted'))
    
    avg_acc_v = np.mean(acc_scores_v)
    avg_f1_v = np.mean(f1_scores_v)
    
    print(f"Valence Accuracy (5-Fold): {avg_acc_v:.4f} (+/- {np.std(acc_scores_v):.4f})")
    print(f"Valence F1 (5-Fold): {avg_f1_v:.4f}")
    
    # Retrain on full dataset for final model saving
    clf_v.fit(X, y_v_bin)
    
    # Generate Confusion Matrix on the last fold (as a visible sample) 
    # Or ideally, one from cross_val_predict but simplistic approach:
    cm_v = confusion_matrix(y_test, y_pred) # Last fold
    plt.figure()
    sns.heatmap(cm_v, annot=True, fmt='d', cmap='Blues', xticklabels=['Low', 'High'], yticklabels=['Low', 'High'])
    plt.title(f'Valence Confusion Matrix (Fold 5)\nAcc: {acc_scores_v[-1]:.2f}')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig('confusion_matrix_valence.png')
    plt.close()

    # ---------------------------------------------------------
    # 3. Classification (Arousal) - Stratified K-Fold CV
    # ---------------------------------------------------------
    print("\n--- Training Arousal Model (5-Fold CV) ---")
    clf_a = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', n_jobs=-1)
    
    acc_scores_a = []
    f1_scores_a = []
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y_a_bin)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y_a_bin[train_idx], y_a_bin[test_idx]
        
        clf_a.fit(X_train, y_train)
        y_pred = clf_a.predict(X_test)
        
        acc_scores_a.append(accuracy_score(y_test, y_pred))
        f1_scores_a.append(f1_score(y_test, y_pred, average='weighted'))
        
    avg_acc_a = np.mean(acc_scores_a)
    avg_f1_a = np.mean(f1_scores_a)

    print(f"Arousal Accuracy (5-Fold): {avg_acc_a:.4f} (+/- {np.std(acc_scores_a):.4f})")
    print(f"Arousal F1 (5-Fold): {avg_f1_a:.4f}")
    
    # Retrain on full dataset for saving
    clf_a.fit(X, y_a_bin)

    # Confusion Matrix (Last Fold)
    cm_a = confusion_matrix(y_test, y_pred)
    plt.figure()
    sns.heatmap(cm_a, annot=True, fmt='d', cmap='Reds', xticklabels=['Low', 'High'], yticklabels=['Low', 'High'])
    plt.title(f'Arousal Confusion Matrix (Fold 5)\nAcc: {acc_scores_a[-1]:.2f}')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig('confusion_matrix_arousal.png')
    plt.close()

    import joblib
    import os
    print("Saving models...")
    # Base dir handling
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    MODEL_DIR = os.path.join(BASE_DIR, 'Outputs', 'Models')
    # fallback if creating
    if not os.path.exists(MODEL_DIR): os.makedirs(MODEL_DIR)
        
    joblib.dump(clf_v, os.path.join(MODEL_DIR, 'rf_valence_model.pkl'))
    joblib.dump(clf_a, os.path.join(MODEL_DIR, 'rf_arousal_model.pkl'))
    print("Models saved.")

    # Save Results to text file for Report generation
    with open('classification_results.txt', 'w') as f:
        f.write(f"Valence Accuracy (Mean 5-Fold): {avg_acc_v:.4f}\n")
        f.write(f"Valence F1 (Mean 5-Fold): {avg_f1_v:.4f}\n")
        f.write(f"Arousal Accuracy (Mean 5-Fold): {avg_acc_a:.4f}\n")
        f.write(f"Arousal F1 (Mean 5-Fold): {avg_f1_a:.4f}\n")
        f.write(f"Valence Counts: {v_counts.tolist()}\n")
        f.write(f"Arousal Counts: {a_counts.tolist()}\n")

if __name__ == "__main__":
    train_phase4()
