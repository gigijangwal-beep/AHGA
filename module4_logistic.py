"""
Module 4: Logistic Regression with GridSearch (Baseline)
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
from sklearn.linear_model import LogisticRegression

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
        "accuracy": acc,
        "auc": auc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "ppv": ppv,
        "npv": npv,
        "fp_rate": fp / (fp + tn + 1e-9)
    }

def main():
    print("\n" + "="*70)
    print("MODULE 4: Logistic Regression with GridSearch")
    print("="*70)
    
    from preprocessing_module import load_preprocessed_data
    data = load_preprocessed_data()
    
    X_train_transformed = data['X_train_transformed']
    X_test_transformed = data['X_test_transformed']
    y_train = data['y_train']
    y_test = data['y_test']
    
    print("\n[INFO] Training Logistic Regression with GridSearch...")
    start_time_lr = time.time()
    
    param_grid_lr = {
        'C': [0.1, 1, 10],
        'penalty': ['l2'],
        'solver': ['lbfgs']
    }
    
    # FIX: Set n_jobs=1 for GridSearchCV to prevent serialization errors
    lr_grid = GridSearchCV(
        LogisticRegression(max_iter=1000, random_state=42, n_jobs=1), 
        param_grid_lr,
        cv=5,
        scoring='roc_auc',
        n_jobs=1,  # CHANGED: 1 prevents multiprocessing crashes
        verbose=1
    )
    
    lr_grid.fit(X_train_transformed, y_train)
    lr_time = time.time() - start_time_lr
    
    y_proba_lr = lr_grid.predict_proba(X_test_transformed)[:, 1]
    y_pred_lr = lr_grid.predict(X_test_transformed)
    lr_metrics = evaluate_classifier(y_test, y_proba_lr)
    
    print(f"\n[INFO] Logistic Regression training time: {lr_time:.2f} seconds")
    print(f"[INFO] Best params: {lr_grid.best_params_}")
    
    print("\n" + "="*70)
    print("Logistic Regression - TEST SET PERFORMANCE")
    print("="*70)
    for key, val in lr_metrics.items():
        print(f"{key.upper():15s}: {val:.4f}")
    print("="*70)
    
    os.makedirs("module_outputs", exist_ok=True)
    
    results = {
        'model_name': 'Logistic Regression',
        'model': lr_grid,
        'metrics': lr_metrics,
        'training_time': lr_time,
        'y_proba': y_proba_lr,
        'y_pred': y_pred_lr,
        'best_params': lr_grid.best_params_
    }
    
    with open("module_outputs/module4_logistic_results.pkl", 'wb') as f:
        pickle.dump(results, f)
    
    table_lr = pd.DataFrame([lr_metrics])
    table_lr['Model'] = 'Logistic Regression'
    table_lr['Training_Time_Sec'] = lr_time
    table_lr.to_csv("module_outputs/module4_logistic_metrics.csv", index=False)
    
    print("\n[INFO] ✅ Module 4 Complete!")

if __name__ == "__main__":
    main()