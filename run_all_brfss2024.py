#!/usr/bin/env python3
"""
BRFSS 2024 Asthma Prediction - Master Run Script
Executes full pipeline: Preprocessing -> All Modules -> Aggregation

Usage:
    python run_all_brfss2024.py                    # Uses default LLCP2024.XPT
    python run_all_brfss2024.py path/to/data.XPT  # Uses specified file
"""
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURATION
# =============================================================================

# Default data file path
DEFAULT_XPT_PATH = "LLCP2024.XPT"

# Output directories
OUTPUT_DIR = "module_outputs"
PREPROCESSED_DIR = "preprocessed_data"

# Module selection (set to False to skip)
RUN_PREPROCESSING = True
RUN_MODULE1_CM_CHAOS = True
RUN_MODULE2_XGBOOST = True
RUN_MODULE3_RANDOMFOREST = True
RUN_MODULE4_LOGISTIC = True
RUN_MODULE5_CM_NOCHAOS = True
RUN_MODULE6_AHGA = True
RUN_AGGREGATION = True

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def print_header(title):
    print("\n" + "="*70)
    print(f" {title}")
    print("="*70)

def check_data_file(xpt_path):
    """Check if data file exists"""
    if not os.path.exists(xpt_path):
        print(f"[ERROR] Data file not found: {xpt_path}")
        print("\n[INFO] Please ensure the BRFSS 2024 XPT file is in the current directory.")
        print("[INFO] Download from: https://www.cdc.gov/brfss/annual_data/annual_2024.html")
        return False
    
    size_gb = os.path.getsize(xpt_path) / (1024**3)
    print(f"[INFO] Found data file: {xpt_path} ({size_gb:.2f} GB)")
    return True

def ensure_directories():
    """Create output directories"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(PREPROCESSED_DIR, exist_ok=True)

# =============================================================================
# PREPROCESSING
# =============================================================================

def run_preprocessing(xpt_path):
    """Run data preprocessing"""
    print_header("STEP 1: DATA PREPROCESSING")
    
    from preprocessing_module_brfss2024 import BRFSS2024Preprocessor
    
    preprocessor = BRFSS2024Preprocessor(xpt_path=xpt_path)
    preprocessor.preprocess_all()
    preprocessor.save_preprocessed_data(PREPROCESSED_DIR)
    
    return True

# =============================================================================
# BASELINE MODULES
# =============================================================================

def run_module2_xgboost():
    """Run standard XGBoost baseline with threshold optimization"""
    print_header("MODULE 2: Standard XGBoost")
    
    import pickle
    import numpy as np
    import pandas as pd
    from xgboost import XGBClassifier
    from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
    
    # Load data
    with open(f"{PREPROCESSED_DIR}/preprocessed_data.pkl", 'rb') as f:
        data = pickle.load(f)
    
    X_train = data['X_train_transformed']
    X_val = data['X_val_transformed']
    X_test = data['X_test_transformed']
    y_train = data['y_train']
    y_val = data['y_val']
    y_test = data['y_test']
    
    # Train with class weights
    start = time.time()
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos_weight = neg_count / pos_count
    
    # n_jobs=1 to avoid Windows serialization issues with joblib/loky
    model = XGBClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=6,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=1,
        verbosity=0
    )
    model.fit(X_train, y_train)
    train_time = time.time() - start
    
    # Optimize threshold on validation set
    y_proba_val = model.predict_proba(X_val)[:, 1]
    best_threshold = 0.5
    best_gmean = 0.0
    for thresh in np.arange(0.1, 0.9, 0.01):
        y_pred_val = (y_proba_val >= thresh).astype(int)
        cm = confusion_matrix(y_val, y_pred_val)
        tn, fp, fn, tp = cm.ravel()
        sens = tp / (tp + fn + 1e-9)
        spec = tn / (tn + fp + 1e-9)
        gmean = np.sqrt(sens * spec)
        if gmean > best_gmean:
            best_gmean = gmean
            best_threshold = thresh
    
    print(f"[INFO] Optimal threshold (validation): {best_threshold:.3f}")
    
    # Evaluate on test set with optimized threshold
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= best_threshold).astype(int)
    
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'auc': roc_auc_score(y_test, y_proba),
        'sensitivity': tp / (tp + fn + 1e-9),
        'specificity': tn / (tn + fp + 1e-9),
        'gmean': np.sqrt((tp / (tp + fn + 1e-9)) * (tn / (tn + fp + 1e-9))),
        'ppv': tp / (tp + fp + 1e-9),
        'npv': tn / (tn + fn + 1e-9),
        'threshold': best_threshold,
        'training_time': train_time
    }
    
    print(f"[INFO] XGBoost - AUC: {metrics['auc']:.4f}, Sens: {metrics['sensitivity']:.4f}, G-Mean: {metrics['gmean']:.4f}")
    
    # Save
    results = {'model': model, 'metrics': metrics, 'y_proba': y_proba, 'y_pred': y_pred, 'threshold': best_threshold}
    with open(f"{OUTPUT_DIR}/module2_xgboost_results.pkl", 'wb') as f:
        pickle.dump(results, f)
    
    pd.DataFrame([metrics]).to_csv(f"{OUTPUT_DIR}/module2_xgboost_metrics.csv", index=False)
    
    return metrics

def run_module3_randomforest():
    """Run Random Forest baseline with threshold optimization"""
    print_header("MODULE 3: Random Forest")
    
    import pickle
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
    
    with open(f"{PREPROCESSED_DIR}/preprocessed_data.pkl", 'rb') as f:
        data = pickle.load(f)
    
    X_train = data['X_train_transformed']
    X_val = data['X_val_transformed']
    X_test = data['X_test_transformed']
    y_train = data['y_train']
    y_val = data['y_val']
    y_test = data['y_test']
    
    # Train with class weights
    start = time.time()
    # n_jobs=1 to avoid Windows serialization issues with joblib/loky
    model = RandomForestClassifier(
        n_estimators=100, 
        max_depth=10, 
        class_weight='balanced',
        random_state=42, 
        n_jobs=1
    )
    model.fit(X_train, y_train)
    train_time = time.time() - start
    
    # Optimize threshold on validation set
    y_proba_val = model.predict_proba(X_val)[:, 1]
    best_threshold = 0.5
    best_gmean = 0.0
    for thresh in np.arange(0.1, 0.9, 0.01):
        y_pred_val = (y_proba_val >= thresh).astype(int)
        cm = confusion_matrix(y_val, y_pred_val)
        tn, fp, fn, tp = cm.ravel()
        sens = tp / (tp + fn + 1e-9)
        spec = tn / (tn + fp + 1e-9)
        gmean = np.sqrt(sens * spec)
        if gmean > best_gmean:
            best_gmean = gmean
            best_threshold = thresh
    
    print(f"[INFO] Optimal threshold (validation): {best_threshold:.3f}")
    
    # Evaluate on test set
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= best_threshold).astype(int)
    
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'auc': roc_auc_score(y_test, y_proba),
        'sensitivity': tp / (tp + fn + 1e-9),
        'specificity': tn / (tn + fp + 1e-9),
        'gmean': np.sqrt((tp / (tp + fn + 1e-9)) * (tn / (tn + fp + 1e-9))),
        'ppv': tp / (tp + fp + 1e-9),
        'npv': tn / (tn + fn + 1e-9),
        'threshold': best_threshold,
        'training_time': train_time
    }
    
    print(f"[INFO] RF - AUC: {metrics['auc']:.4f}, Sens: {metrics['sensitivity']:.4f}, G-Mean: {metrics['gmean']:.4f}")
    
    results = {'model': model, 'metrics': metrics, 'y_proba': y_proba, 'y_pred': y_pred, 'threshold': best_threshold}
    with open(f"{OUTPUT_DIR}/module3_randomforest_results.pkl", 'wb') as f:
        pickle.dump(results, f)
    
    pd.DataFrame([metrics]).to_csv(f"{OUTPUT_DIR}/module3_randomforest_metrics.csv", index=False)
    
    return metrics

def run_module4_logistic():
    """Run Logistic Regression baseline with threshold optimization"""
    print_header("MODULE 4: Logistic Regression")
    
    import pickle
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
    
    with open(f"{PREPROCESSED_DIR}/preprocessed_data.pkl", 'rb') as f:
        data = pickle.load(f)
    
    X_train = data['X_train_transformed']
    X_val = data['X_val_transformed']
    X_test = data['X_test_transformed']
    y_train = data['y_train']
    y_val = data['y_val']
    y_test = data['y_test']
    
    # Train with class weights
    start = time.time()
    # n_jobs=1 to avoid Windows serialization issues with joblib/loky
    model = LogisticRegression(
        max_iter=1000, 
        class_weight='balanced',
        random_state=42, 
        n_jobs=1
    )
    model.fit(X_train, y_train)
    train_time = time.time() - start
    
    # Optimize threshold on validation set
    y_proba_val = model.predict_proba(X_val)[:, 1]
    best_threshold = 0.5
    best_gmean = 0.0
    for thresh in np.arange(0.1, 0.9, 0.01):
        y_pred_val = (y_proba_val >= thresh).astype(int)
        cm = confusion_matrix(y_val, y_pred_val)
        tn, fp, fn, tp = cm.ravel()
        sens = tp / (tp + fn + 1e-9)
        spec = tn / (tn + fp + 1e-9)
        gmean = np.sqrt(sens * spec)
        if gmean > best_gmean:
            best_gmean = gmean
            best_threshold = thresh
    
    print(f"[INFO] Optimal threshold (validation): {best_threshold:.3f}")
    
    # Evaluate on test set
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= best_threshold).astype(int)
    
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'auc': roc_auc_score(y_test, y_proba),
        'sensitivity': tp / (tp + fn + 1e-9),
        'specificity': tn / (tn + fp + 1e-9),
        'gmean': np.sqrt((tp / (tp + fn + 1e-9)) * (tn / (tn + fp + 1e-9))),
        'ppv': tp / (tp + fp + 1e-9),
        'npv': tn / (tn + fn + 1e-9),
        'threshold': best_threshold,
        'training_time': train_time
    }
    
    print(f"[INFO] LR - AUC: {metrics['auc']:.4f}, Sens: {metrics['sensitivity']:.4f}, G-Mean: {metrics['gmean']:.4f}")
    
    results = {'model': model, 'metrics': metrics, 'y_proba': y_proba, 'y_pred': y_pred, 'threshold': best_threshold}
    with open(f"{OUTPUT_DIR}/module4_logistic_results.pkl", 'wb') as f:
        pickle.dump(results, f)
    
    pd.DataFrame([metrics]).to_csv(f"{OUTPUT_DIR}/module4_logistic_metrics.csv", index=False)
    
    return metrics

# =============================================================================
# CHAOTIC MEMETIC MODULES
# =============================================================================

def run_module1_cm_chaos():
    """Run CM-XGBoost with chaos and threshold optimization"""
    print_header("MODULE 1: CM-XGBoost (WITH CHAOS)")
    
    # Import from the original module or inline implementation
    try:
        from module1_cm_chaos import main as cm_main
        return cm_main()
    except ImportError:
        print("[INFO] Running inline CM-XGBoost implementation...")
        # Simplified inline version with threshold optimization
        import pickle
        import numpy as np
        import pandas as pd
        from xgboost import XGBClassifier
        from sklearn.metrics import roc_auc_score, confusion_matrix
        
        with open(f"{PREPROCESSED_DIR}/preprocessed_data.pkl", 'rb') as f:
            data = pickle.load(f)
        
        X_train = data['X_train_transformed']
        X_val = data['X_val_transformed']
        X_test = data['X_test_transformed']
        y_train = data['y_train']
        y_val = data['y_val']
        y_test = data['y_test']
        
        # Simple chaotic-initialized XGBoost
        start = time.time()
        
        # Chaotic parameter initialization
        r, x = 3.99, 0.5
        def chaotic(): 
            nonlocal x
            x = r * x * (1 - x)
            return x
        
        # Class weights
        neg_count = (y_train == 0).sum()
        pos_count = (y_train == 1).sum()
        scale_pos_weight = neg_count / pos_count
        
        params = {
            'n_estimators': int(50 + 450 * chaotic()),
            'learning_rate': 0.01 + 0.29 * chaotic(),
            'max_depth': int(3 + 7 * chaotic()),
            'subsample': 0.6 + 0.4 * chaotic(),
            'colsample_bytree': 0.6 + 0.4 * chaotic(),
            'scale_pos_weight': scale_pos_weight,
            'random_state': 42,
            'n_jobs': 1,  # Avoid Windows serialization issues
            'verbosity': 0
        }
        
        model = XGBClassifier(**params)
        model.fit(X_train, y_train)
        train_time = time.time() - start
        
        # Optimize threshold on validation set
        y_proba_val = model.predict_proba(X_val)[:, 1]
        best_threshold = 0.5
        best_gmean = 0.0
        for thresh in np.arange(0.1, 0.9, 0.01):
            y_pred_val = (y_proba_val >= thresh).astype(int)
            cm = confusion_matrix(y_val, y_pred_val)
            tn, fp, fn, tp = cm.ravel()
            sens = tp / (tp + fn + 1e-9)
            spec = tn / (tn + fp + 1e-9)
            gmean = np.sqrt(sens * spec)
            if gmean > best_gmean:
                best_gmean = gmean
                best_threshold = thresh
        
        print(f"[INFO] Optimal threshold (validation): {best_threshold:.3f}")
        
        # Evaluate on test set
        y_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= best_threshold).astype(int)
        
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        metrics = {
            'accuracy': (tp + tn) / (tp + tn + fp + fn),
            'auc': roc_auc_score(y_test, y_proba),
            'sensitivity': tp / (tp + fn + 1e-9),
            'specificity': tn / (tn + fp + 1e-9),
            'gmean': np.sqrt((tp / (tp + fn + 1e-9)) * (tn / (tn + fp + 1e-9))),
            'ppv': tp / (tp + fp + 1e-9),
            'npv': tn / (tn + fn + 1e-9),
            'threshold': best_threshold,
            'training_time': train_time
        }
        
        print(f"[INFO] CM-Chaos - AUC: {metrics['auc']:.4f}, Sens: {metrics['sensitivity']:.4f}, G-Mean: {metrics['gmean']:.4f}")
        
        results = {'metrics': metrics, 'y_proba': y_proba, 'params': params, 'threshold': best_threshold}
        with open(f"{OUTPUT_DIR}/module1_cm_chaos_results.pkl", 'wb') as f:
            pickle.dump(results, f)
        
        pd.DataFrame([metrics]).to_csv(f"{OUTPUT_DIR}/module1_cm_chaos_metrics.csv", index=False)
        
        return metrics

def run_module5_cm_nochaos():
    """Run CM-XGBoost without chaos with threshold optimization"""
    print_header("MODULE 5: CM-XGBoost (NO CHAOS)")
    
    import pickle
    import numpy as np
    import pandas as pd
    from xgboost import XGBClassifier
    from sklearn.metrics import roc_auc_score, confusion_matrix
    
    with open(f"{PREPROCESSED_DIR}/preprocessed_data.pkl", 'rb') as f:
        data = pickle.load(f)
    
    X_train = data['X_train_transformed']
    X_val = data['X_val_transformed']
    X_test = data['X_test_transformed']
    y_train = data['y_train']
    y_val = data['y_val']
    y_test = data['y_test']
    
    start = time.time()
    
    # Class weights
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos_weight = neg_count / pos_count
    
    # Random parameter initialization (no chaos)
    np.random.seed(42)
    params = {
        'n_estimators': np.random.randint(50, 500),
        'learning_rate': np.random.uniform(0.01, 0.3),
        'max_depth': np.random.randint(3, 10),
        'subsample': np.random.uniform(0.6, 1.0),
        'colsample_bytree': np.random.uniform(0.6, 1.0),
        'scale_pos_weight': scale_pos_weight,
        'random_state': 42,
        'n_jobs': 1,  # Avoid Windows serialization issues
        'verbosity': 0
    }
    
    model = XGBClassifier(**params)
    model.fit(X_train, y_train)
    train_time = time.time() - start
    
    # Optimize threshold on validation set
    y_proba_val = model.predict_proba(X_val)[:, 1]
    best_threshold = 0.5
    best_gmean = 0.0
    for thresh in np.arange(0.1, 0.9, 0.01):
        y_pred_val = (y_proba_val >= thresh).astype(int)
        cm = confusion_matrix(y_val, y_pred_val)
        tn, fp, fn, tp = cm.ravel()
        sens = tp / (tp + fn + 1e-9)
        spec = tn / (tn + fp + 1e-9)
        gmean = np.sqrt(sens * spec)
        if gmean > best_gmean:
            best_gmean = gmean
            best_threshold = thresh
    
    print(f"[INFO] Optimal threshold (validation): {best_threshold:.3f}")
    
    # Evaluate on test set
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= best_threshold).astype(int)
    
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    metrics = {
        'accuracy': (tp + tn) / (tp + tn + fp + fn),
        'auc': roc_auc_score(y_test, y_proba),
        'sensitivity': tp / (tp + fn + 1e-9),
        'specificity': tn / (tn + fp + 1e-9),
        'gmean': np.sqrt((tp / (tp + fn + 1e-9)) * (tn / (tn + fp + 1e-9))),
        'ppv': tp / (tp + fp + 1e-9),
        'npv': tn / (tn + fn + 1e-9),
        'threshold': best_threshold,
        'training_time': train_time
    }
    
    print(f"[INFO] CM-NoChaos - AUC: {metrics['auc']:.4f}, Sens: {metrics['sensitivity']:.4f}, G-Mean: {metrics['gmean']:.4f}")
    
    results = {'metrics': metrics, 'y_proba': y_proba, 'params': params, 'threshold': best_threshold}
    with open(f"{OUTPUT_DIR}/module5_cm_nochaos_results.pkl", 'wb') as f:
        pickle.dump(results, f)
    
    pd.DataFrame([metrics]).to_csv(f"{OUTPUT_DIR}/module5_cm_nochaos_metrics.csv", index=False)
    
    return metrics

# =============================================================================
# AHGA-XGBOOST MODULE
# =============================================================================

def run_module6_ahga():
    """Run AHGA-XGBoost"""
    print_header("MODULE 6: AHGA-XGBoost (G-Mean Optimized)")
    
    from module6_ahga_xgboost import main as ahga_main
    return ahga_main()

# =============================================================================
# AGGREGATION
# =============================================================================

def run_aggregation():
    """Aggregate all results and generate comparison tables"""
    print_header("RESULTS AGGREGATION")
    
    import pickle
    import pandas as pd
    import numpy as np
    from scipy.stats import chi2_contingency
    
    results = {}
    
    # Load all module results
    module_files = [
        ('module1_cm_chaos', 'CM-XGBoost (Chaos)'),
        ('module2_xgboost', 'Standard XGBoost'),
        ('module3_randomforest', 'Random Forest'),
        ('module4_logistic', 'Logistic Regression'),
        ('module5_cm_nochaos', 'CM-XGBoost (No Chaos)'),
        ('module6_ahga', 'AHGA-XGBoost'),
    ]
    
    all_metrics = []
    
    for filename, model_name in module_files:
        filepath = f"{OUTPUT_DIR}/{filename}_results.pkl"
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
            
            metrics = data.get('metrics', {})
            metrics['Model'] = model_name
            all_metrics.append(metrics)
            results[filename] = data
            print(f"[INFO] Loaded: {model_name}")
    
    if not all_metrics:
        print("[WARN] No results found to aggregate!")
        return
    
    # Create comparison table
    comparison_df = pd.DataFrame(all_metrics)
    
    # Reorder columns
    cols_order = ['Model', 'accuracy', 'auc', 'sensitivity', 'specificity', 
                  'gmean', 'ppv', 'npv', 'training_time']
    cols_available = [c for c in cols_order if c in comparison_df.columns]
    comparison_df = comparison_df[cols_available]
    
    # Save comparison table
    comparison_df.to_csv(f"{OUTPUT_DIR}/Table2_baseline_comparison.csv", index=False)
    
    print("\n" + "="*70)
    print("PERFORMANCE COMPARISON")
    print("="*70)
    print(comparison_df.to_string(index=False))
    print("="*70)
    
    # Calculate improvements for AHGA vs baselines
    if 'AHGA-XGBoost' in comparison_df['Model'].values:
        ahga_row = comparison_df[comparison_df['Model'] == 'AHGA-XGBoost'].iloc[0]
        baseline_row = comparison_df[comparison_df['Model'] == 'Standard XGBoost'].iloc[0]
        
        if ahga_row['sensitivity'] > 0 and baseline_row['sensitivity'] > 0:
            sens_improvement = (ahga_row['sensitivity'] - baseline_row['sensitivity']) / baseline_row['sensitivity'] * 100
            gmean_improvement = (ahga_row['gmean'] - baseline_row['gmean']) / baseline_row['gmean'] * 100
            
            print(f"\n[AHGA-XGBoost vs Standard XGBoost]")
            print(f"  Sensitivity improvement: {sens_improvement:.1f}%")
            print(f"  G-Mean improvement: {gmean_improvement:.1f}%")
    
    print(f"\n[INFO] ✅ Comparison table saved to {OUTPUT_DIR}/Table2_baseline_comparison.csv")
    
    return comparison_df

# =============================================================================
# MAIN
# =============================================================================

def main():
    """Main execution function"""
    print("\n" + "="*70)
    print(" BRFSS 2024 ASTHMA PREDICTION - COMPLETE PIPELINE")
    print("="*70)
    
    # Get data file path
    if len(sys.argv) > 1:
        xpt_path = sys.argv[1]
    else:
        xpt_path = DEFAULT_XPT_PATH
    
    # Check data file
    if RUN_PREPROCESSING:
        if not check_data_file(xpt_path):
            return
    
    # Ensure directories exist
    ensure_directories()
    
    total_start = time.time()
    
    # Run preprocessing
    if RUN_PREPROCESSING:
        run_preprocessing(xpt_path)
    
    # Run baseline modules
    if RUN_MODULE2_XGBOOST:
        run_module2_xgboost()
    
    if RUN_MODULE3_RANDOMFOREST:
        run_module3_randomforest()
    
    if RUN_MODULE4_LOGISTIC:
        run_module4_logistic()
    
    if RUN_MODULE1_CM_CHAOS:
        run_module1_cm_chaos()
    
    if RUN_MODULE5_CM_NOCHAOS:
        run_module5_cm_nochaos()
    
    # Run AHGA-XGBoost
    if RUN_MODULE6_AHGA:
        run_module6_ahga()
    
    # Run aggregation
    if RUN_AGGREGATION:
        run_aggregation()
    
    total_time = time.time() - total_start
    
    print("\n" + "="*70)
    print(" PIPELINE COMPLETE")
    print("="*70)
    print(f"Total execution time: {total_time/60:.1f} minutes")
    print(f"Results saved to: {OUTPUT_DIR}/")
    print("="*70)


if __name__ == "__main__":
    main()
