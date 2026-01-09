"""
Module 3: Random Forest with GridSearch (Baseline)
"""
import os
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import time
import pickle
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier

np.random.seed(42)

def evaluate_classifier(y_true, y_proba, threshold=0.5):
    y_pred = (y_proba >= threshold).astype(int)
    acc = accuracy_score(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true, y_proba)
    except Exception:
        auc = np.nan
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn + 1e-9)
    specificity = tn / (tn + fp + 1e-9)
    ppv = tp / (tp + fp + 1e-9)
    npv = tn / (tn + fn + 1e-9)
    return {
        "accuracy": acc, "auc": auc, "sensitivity": sensitivity, "specificity": specificity,
        "ppv": ppv, "npv": npv, "fp_rate": fp / (fp + tn + 1e-9)
    }

def main():
    print("\n" + "="*70)
    print("MODULE 3: Random Forest with GridSearch")
    print("="*70)
    
    from preprocessing_module import load_preprocessed_data
    data = load_preprocessed_data()
    
    X_train_transformed = data['X_train_transformed']
    X_test_transformed = data['X_test_transformed']
    y_train = data['y_train']
    y_test = data['y_test']
    
    print("\n[INFO] Training Random Forest with GridSearch...")
    start_time_rf = time.time()
    
    param_grid_rf = {
        'n_estimators': [100, 200],
        'max_depth': [5, 10, None],
        'min_samples_split': [2, 5]
    }
    
    # FIX: Set n_jobs=1 to prevent serialization error
    rf_grid = GridSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=1),
        param_grid_rf,
        cv=5,
        scoring='roc_auc',
        n_jobs=1, # CHANGED: 1 prevents multiprocessing crashes
        verbose=1
    )
    
    rf_grid.fit(X_train_transformed, y_train)
    rf_time = time.time() - start_time_rf
    
    y_proba_rf = rf_grid.predict_proba(X_test_transformed)[:, 1]
    y_pred_rf = rf_grid.predict(X_test_transformed)
    rf_metrics = evaluate_classifier(y_test, y_proba_rf)
    
    print(f"\n[INFO] Random Forest training time: {rf_time:.2f} seconds")
    print(f"[INFO] Best params: {rf_grid.best_params_}")
    
    os.makedirs("module_outputs", exist_ok=True)
    results = {
        'model_name': 'Random Forest',
        'model': rf_grid,
        'metrics': rf_metrics,
        'training_time': rf_time,
        'y_proba': y_proba_rf,
        'y_pred': y_pred_rf,
        'best_params': rf_grid.best_params_
    }
    with open("module_outputs/module3_randomforest_results.pkl", 'wb') as f:
        pickle.dump(results, f)
    
    table_rf = pd.DataFrame([rf_metrics])
    table_rf['Model'] = 'Random Forest'
    table_rf['Training_Time_Sec'] = rf_time
    table_rf.to_csv("module_outputs/module3_randomforest_metrics.csv", index=False)
    print("\n[INFO] ✅ Module 3 Complete!")

if __name__ == "__main__":
    main()