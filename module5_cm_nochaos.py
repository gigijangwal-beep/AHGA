"""
Module 5: CM-XGBoost WITHOUT Chaos (Ablation Study)
"""
import os
import sys
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import time
import pickle

np.random.seed(42)

# Ensure current directory is in path so we can import module1
sys.path.append(os.getcwd())
try:
    from module1_cm_chaos import ChaoticMemeticOptimizer, evaluate_classifier
except ImportError:
    # Fallback if module1 is not found
    print("[ERROR] Could not import module1_cm_chaos. Make sure it is in the same directory.")
    sys.exit(1)

def main():
    print("\n" + "="*70)
    print("MODULE 5: CM-XGBoost WITHOUT Chaos (Ablation)")
    print("="*70)
    
    from preprocessing_module import load_preprocessed_data
    data = load_preprocessed_data()
    
    X_train_transformed = data['X_train_transformed']
    X_test_transformed = data['X_test_transformed']
    y_train = data['y_train']
    y_test = data['y_test']
    feature_names_list = data['feature_names']
    
    print("\n[INFO] Training CM-XGBoost WITHOUT CHAOS (Random Initialization)...")
    cm_no_chaos = ChaoticMemeticOptimizer(
        n_population=25,
        n_generations=12,
        crossover_rate=0.8,
        mutation_rate=0.15,
        elite_size=0.15,
        use_chaos=False 
    )
    
    start_time_cm_random = time.time()
    cm_no_chaos.fit(X_train_transformed, y_train, feature_names=feature_names_list)
    cm_random_time = time.time() - start_time_cm_random
    
    y_proba_cm_random = cm_no_chaos.predict_proba(X_test_transformed)[:, 1]
    y_pred_cm_random = cm_no_chaos.predict(X_test_transformed)
    cm_random_metrics = evaluate_classifier(y_test, y_proba_cm_random)
    
    print(f"\n[INFO] CM-XGBoost (No Chaos) training time: {cm_random_time:.2f} seconds")
    
    os.makedirs("module_outputs", exist_ok=True)
    results = {
        'model_name': 'CM-XGBoost (No Chaos)',
        'model': cm_no_chaos,
        'metrics': cm_random_metrics,
        'training_time': cm_random_time,
        'y_proba': y_proba_cm_random,
        'y_pred': y_pred_cm_random,
        'history': cm_no_chaos.history,
        'best_params': cm_no_chaos.best_individual.get_xgb_params()
    }
    
    with open("module_outputs/module5_cm_nochaos_results.pkl", 'wb') as f:
        pickle.dump(results, f)
    
    table_cm_random = pd.DataFrame([cm_random_metrics])
    table_cm_random['Model'] = 'CM-XGBoost (No Chaos)'
    table_cm_random['Training_Time_Sec'] = cm_random_time
    table_cm_random.to_csv("module_outputs/module5_cm_nochaos_metrics.csv", index=False)
    
    history_df = pd.DataFrame(cm_no_chaos.history, columns=['best_fitness', 'avg_fitness'])
    history_df['generation'] = range(1, len(history_df) + 1)
    history_df.to_csv("module_outputs/module5_cm_nochaos_evolution_history.csv", index=False)
    
    print("\n[INFO] ✅ Module 5 Complete!")

if __name__ == "__main__":
    main()