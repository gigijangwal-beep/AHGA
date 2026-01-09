"""
Master Orchestration Script
This script manages the execution of all modules in the correct order
Updated to include Module 6: AHGA-XGBoost
"""
import os
import sys
import subprocess
import time
from datetime import datetime

def print_header(text):
    """Print formatted header"""
    print("\n" + "="*80)
    print(text.center(80))
    print("="*80 + "\n")

def run_module(module_name, module_file):
    """Run a single module and report status"""
    print(f"\n[INFO] Starting {module_name}...")
    print(f"[INFO] Executing: python {module_file}")
    print("-" * 80)
    
    start_time = time.time()
    
    try:
        result = subprocess.run(
            ['python', module_file],
            capture_output=False,
            text=True,
            check=True
        )
        
        elapsed = time.time() - start_time
        print("-" * 80)
        print(f"[INFO] ✅ {module_name} completed successfully in {elapsed:.2f}s")
        return True, elapsed
        
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start_time
        print("-" * 80)
        print(f"[ERROR] ❌ {module_name} failed after {elapsed:.2f}s")
        print(f"[ERROR] Error: {e}")
        return False, elapsed

def main():
    print_header("MASTER ORCHESTRATION SCRIPT (WITH AHGA)")
    print(f"[INFO] Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("[INFO] Includes Module 6: Advanced Hybrid Genetic Algorithm")
    
    total_start = time.time()
    
    # Step 1: Preprocessing
    print_header("STEP 1: DATA PREPROCESSING")
    print("[INFO] This step prepares the data for all algorithm modules")
    
    from preprocessing_module import DataPreprocessor
    
    preprocessor = DataPreprocessor()
    preprocessor.preprocess_all()
    preprocessor.save_preprocessed_data()
    
    print("[INFO] ✅ Preprocessing completed successfully!")
    
    # Step 2: Run all algorithm modules in parallel (or sequentially)
    print_header("STEP 2: RUNNING ALGORITHM MODULES")
    print("[INFO] You can run these modules in parallel for faster execution")
    print("[INFO] Running sequentially for demonstration...")
    
    # Updated modules list - includes Module 6 AHGA
    modules = [
        ("Module 1: CM-XGBoost (Chaos)", "module1_cm_chaos.py"),
        ("Module 2: Standard XGBoost", "module2_xgboost.py"),
        ("Module 3: Random Forest", "module3_randomforest.py"),
        ("Module 4: Logistic Regression", "module4_logistic.py"),
        ("Module 5: CM-XGBoost (No Chaos)", "module5_cm_nochaos.py"),
        ("Module 6: AHGA-XGBoost (NEW)", "module6_ahga.py"),  # NEW MODULE
    ]
    
    results_summary = []
    
    for module_name, module_file in modules:
        # Check if module file exists
        if not os.path.exists(module_file):
            print(f"[WARN] {module_file} not found, skipping...")
            results_summary.append({
                'module': module_name,
                'success': False,
                'time': 0,
                'skipped': True
            })
            continue
            
        success, elapsed = run_module(module_name, module_file)
        results_summary.append({
            'module': module_name,
            'success': success,
            'time': elapsed,
            'skipped': False
        })
    
    # Check if all modules succeeded
    all_success = all(r['success'] for r in results_summary if not r.get('skipped', False))
    
    if not all_success:
        print_header("WARNING: SOME MODULES FAILED")
        for r in results_summary:
            if r.get('skipped', False):
                status = "⏭️ SKIPPED"
            elif r['success']:
                status = "✅"
            else:
                status = "❌"
            print(f"{status} {r['module']}: {r['time']:.2f}s")
        print("\n[WARN] Final aggregation will proceed with available results only")
    else:
        print_header("ALL MODULES COMPLETED SUCCESSFULLY")
        for r in results_summary:
            if r.get('skipped', False):
                print(f"⏭️ {r['module']}: SKIPPED (file not found)")
            else:
                print(f"✅ {r['module']}: {r['time']:.2f}s")
    
    # Step 3: Final Aggregation
    print_header("STEP 3: FINAL AGGREGATION & VISUALIZATION")
    print("[INFO] Combining all results and generating publication-ready outputs...")
    
    # Use updated aggregation if available, else fall back to original
    aggregation_file = "final_aggregation.py"
    if os.path.exists("final_aggregation_updated.py"):
        aggregation_file = "final_aggregation_updated.py"
        print("[INFO] Using updated aggregation (with AHGA support)")
    
    success, elapsed = run_module("Final Aggregation", aggregation_file)
    
    if not success:
        print("[ERROR] Final aggregation failed!")
        return
    
    # Summary
    total_time = time.time() - total_start
    
    print_header("EXECUTION SUMMARY")
    print(f"[INFO] Total Execution Time: {total_time:.2f}s ({total_time/60:.2f} minutes)")
    print(f"[INFO] End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    print("\n" + "="*80)
    print("✅ ALL ANALYSES COMPLETE!".center(80))
    print("="*80)
    
    print("\n📦 OUTPUTS AVAILABLE:")
    print("  1. preprocessed_data/ - Preprocessed data files")
    print("  2. module_outputs/ - Individual module results")
    print("  3. final_outputs/ - Combined tables and figures")
    print("  4. analysis_results_complete.zip - Downloadable archive")
    
    print("\n💡 TIP: Download 'analysis_results_complete.zip' for all results!")
    print("="*80)

if __name__ == "__main__":
    main()
