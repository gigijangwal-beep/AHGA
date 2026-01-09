"""
Module 2: Standard XGBoost with GridSearch (Baseline)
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
from xgboost import XGBClassifier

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
    print("MODULE 2: Standard XGBoost with GridSearch")
    print("="*70)
    
    from preprocessing_module import load_preprocessed_data
    data = load_preprocessed_data()
    
    X_train_transformed = data['X_train_transformed']
    X_test_transformed = data['X_test_transformed']
    y_train = data['y_train']
    y_test = data['y_test']
    
    print("\n[INFO] Training Standard XGBoost with GridSearch...")
    start_time_base = time.time()
    
    param_grid_xgb = {
        'n_estimators': [100, 200],
        'learning_rate': [0.01, 0.1],
        'max_depth': [5, 7],
        'subsample': [0.7, 0.9],
        'colsample_bytree': [0.7, 0.9]
    }
    
    # FIX: Set n_jobs=1 to prevent serialization error
    xgb_grid = GridSearchCV(
        XGBClassifier(objective='binary:logistic', eval_metric='auc', random_state=42, n_jobs=1),
        param_grid_xgb,
        cv=5,
        scoring='roc_auc',
        n_jobs=1, # CHANGED: 1 prevents multiprocessing crashes
        verbose=1
    )
    
    xgb_grid.fit(X_train_transformed, y_train)
    xgb_baseline_time = time.time() - start_time_base
    
    y_proba_xgb = xgb_grid.predict_proba(X_test_transformed)[:, 1]
    y_pred_xgb = xgb_grid.predict(X_test_transformed)
    xgb_metrics = evaluate_classifier(y_test, y_proba_xgb)
    
    print(f"\n[INFO] Standard XGBoost training time: {xgb_baseline_time:.2f} seconds")
    print(f"[INFO] Best params: {xgb_grid.best_params_}")
    
    os.makedirs("module_outputs", exist_ok=True)
    results = {
        'model_name': 'Standard XGBoost',
        'model': xgb_grid,
        'metrics': xgb_metrics,
        'training_time': xgb_baseline_time,
        'y_proba': y_proba_xgb,
        'y_pred': y_pred_xgb,
        'best_params': xgb_grid.best_params_
    }
    with open("module_outputs/module2_xgboost_results.pkl", 'wb') as f:
        pickle.dump(results, f)
    
    table_xgb = pd.DataFrame([xgb_metrics])
    table_xgb['Model'] = 'Standard XGBoost'
    table_xgb['Training_Time_Sec'] = xgb_baseline_time
    table_xgb.to_csv("module_outputs/module2_xgboost_metrics.csv", index=False)
    print("\n[INFO] ✅ Module 2 Complete!")

if __name__ == "__main__":
    main()