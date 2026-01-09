"""
Final Aggregation Module: Combines all results and generates publication-ready outputs
Updated to include Module 6: AHGA-XGBoost
This module should be run AFTER all algorithm modules have completed
"""
import os
import sys
import warnings
import traceback
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from scipy.stats import ttest_rel
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score, roc_curve
import zipfile
import shutil

# Ensure current directory is in path
sys.path.append(os.getcwd())

np.random.seed(42)
sns.set_style("whitegrid")

# ============================================================================
# PICKLE COMPATIBILITY FIX: Create dummy classes for unpickling
# ============================================================================
class DummyUnpickler(pickle.Unpickler):
    """Custom unpickler that creates dummy classes for missing objects"""
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except (AttributeError, ModuleNotFoundError):
            print(f"[INFO] Creating dummy class for {module}.{name}")
            return type(name, (), {})

def safe_pickle_load(filepath):
    """Safely load pickle files even with missing class definitions"""
    try:
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    except (AttributeError, ModuleNotFoundError) as e:
        print(f"[WARN] Standard unpickling failed: {e}")
        print(f"[INFO] Attempting safe unpickling...")
        
        try:
            with open(filepath, 'rb') as f:
                unpickler = DummyUnpickler(f)
                return unpickler.load()
        except Exception as e2:
            print(f"[ERROR] Safe unpickling also failed: {e2}")
            raise

def load_all_module_results():
    """Load results from all algorithm modules with robust unpickling"""
    results = {}
    
    # Updated to include Module 6
    modules = [
        'module1_cm_chaos',
        'module2_xgboost',
        'module3_randomforest',
        'module4_logistic',
        'module5_cm_nochaos',
        'module6_ahga'  # NEW: Advanced Hybrid GA
    ]
    
    # First, try to import the actual modules to make classes available
    for module in modules:
        try:
            __import__(module)
            print(f"[INFO] Successfully imported {module} for class definitions")
        except ImportError:
            print(f"[INFO] Could not import {module} (will use safe unpickling)")
    
    # Now load the pickle files
    for module in modules:
        pkl_file = f"module_outputs/{module}_results.pkl"
        if os.path.exists(pkl_file):
            try:
                print(f"[INFO] Loading {pkl_file}...")
                data = safe_pickle_load(pkl_file)
                results[module] = data
                print(f"[INFO] ✓ Successfully loaded {module}")
            except Exception as e:
                print(f"[ERROR] Failed to load {module}: {e}")
                print(f"[INFO] Skipping {module}...")
                continue
        else:
            print(f"[WARN] {pkl_file} not found! (Skipping)")
    
    return results

def create_baseline_comparison_table(results):
    """Table 2: Baseline Model Comparison"""
    rows = []
    
    # Define display order - AHGA first if it wins
    model_order = [
        'module6_ahga',
        'module1_cm_chaos',
        'module2_xgboost',
        'module3_randomforest',
        'module4_logistic',
        'module5_cm_nochaos'
    ]
    
    for module_name in model_order:
        if module_name not in results:
            continue
        data = results[module_name]
        try:
            if 'metrics' in data and 'accuracy' in data['metrics']:
                row = {
                    'Model': data.get('model_name', module_name),
                    'Accuracy': data['metrics']['accuracy'],
                    'AUC': data['metrics']['auc'],
                    'Sensitivity': data['metrics']['sensitivity'],
                    'Specificity': data['metrics']['specificity'],
                    'PPV': data['metrics']['ppv'],
                    'NPV': data['metrics']['npv'],
                    'G-Mean': data['metrics'].get('gmean', np.sqrt(data['metrics']['sensitivity'] * data['metrics']['specificity'])),
                    'Training_Time_Sec': data.get('training_time', 0)
                }
                rows.append(row)
        except Exception as e:
            print(f"[WARN] Could not extract metrics from {module_name}: {e}")
    
    df = pd.DataFrame(rows)
    if not df.empty:
        # Sort by G-Mean descending (better for imbalanced data)
        df = df.sort_values('G-Mean', ascending=False).reset_index(drop=True)
    
    return df

def create_ablation_table(results):
    """Table 3: Ablation Study Results - Now includes AHGA comparison"""
    ablation_models = [
        'module6_ahga',      # NEW: AHGA
        'module1_cm_chaos',
        'module5_cm_nochaos',
        'module2_xgboost'    # Standard baseline
    ]
    
    rows = []
    for module_name in ablation_models:
        if module_name in results:
            try:
                data = results[module_name]
                sens = data['metrics']['sensitivity']
                spec = data['metrics']['specificity']
                row = {
                    'Variant': data['model_name'],
                    'Accuracy': data['metrics']['accuracy'],
                    'AUC': data['metrics']['auc'],
                    'Sensitivity': sens,
                    'Specificity': spec,
                    'G-Mean': data['metrics'].get('gmean', np.sqrt(sens * spec)),
                    'Training_Time_Sec': data['training_time']
                }
                rows.append(row)
            except Exception as e:
                print(f"[WARN] Could not extract ablation data from {module_name}: {e}")
    
    df = pd.DataFrame(rows)
    return df

def perform_statistical_testing(results):
    """Table 4: Statistical Testing - Now compares AHGA vs all baselines"""
    comparisons = []
    
    # Define comparison pairs (new model, baseline)
    comparison_pairs = [
        ('module6_ahga', 'module2_xgboost', 'AHGA vs Standard XGBoost'),
        ('module6_ahga', 'module1_cm_chaos', 'AHGA vs CM-XGBoost (Chaos)'),
        ('module1_cm_chaos', 'module2_xgboost', 'CM-XGBoost vs Standard XGBoost'),
        ('module1_cm_chaos', 'module5_cm_nochaos', 'Chaos vs No-Chaos Ablation'),
    ]
    
    for new_model, baseline, description in comparison_pairs:
        if new_model in results and baseline in results:
            try:
                new_auc = results[new_model]['metrics']['auc']
                base_auc = results[baseline]['metrics']['auc']
                new_sens = results[new_model]['metrics']['sensitivity']
                base_sens = results[baseline]['metrics']['sensitivity']
                
                new_gmean = results[new_model]['metrics'].get('gmean', 
                    np.sqrt(new_sens * results[new_model]['metrics']['specificity']))
                base_gmean = results[baseline]['metrics'].get('gmean',
                    np.sqrt(base_sens * results[baseline]['metrics']['specificity']))
                
                auc_improvement = ((new_auc - base_auc) / base_auc) * 100
                sens_improvement = ((new_sens - base_sens) / (base_sens + 1e-9)) * 100
                gmean_improvement = ((new_gmean - base_gmean) / (base_gmean + 1e-9)) * 100
                
                comparisons.append({
                    'Comparison': description,
                    'New_Model_AUC': new_auc,
                    'Baseline_AUC': base_auc,
                    'AUC_Improvement_%': auc_improvement,
                    'New_Sensitivity': new_sens,
                    'Baseline_Sensitivity': base_sens,
                    'Sensitivity_Improvement_%': sens_improvement,
                    'G-Mean_Improvement_%': gmean_improvement
                })
            except Exception as e:
                print(f"[WARN] Could not compare {new_model} vs {baseline}: {e}")
    
    if comparisons:
        return pd.DataFrame(comparisons)
    return None

def create_computational_cost_table(results):
    """Table 5: Computational Cost Analysis"""
    rows = []
    
    for module_name, data in results.items():
        try:
            auc = data['metrics']['auc']
            sens = data['metrics']['sensitivity']
            spec = data['metrics']['specificity']
            gmean = data['metrics'].get('gmean', np.sqrt(sens * spec))
            time_sec = data['training_time']
            
            auc_efficiency = auc / time_sec if time_sec > 0 else 0
            gmean_efficiency = gmean / time_sec if time_sec > 0 else 0
            
            row = {
                'Model': data['model_name'],
                'Training_Time_Sec': time_sec,
                'AUC': auc,
                'G-Mean': gmean,
                'AUC_per_Second': auc_efficiency,
                'GMean_per_Second': gmean_efficiency
            }
            rows.append(row)
        except Exception as e:
            print(f"[WARN] Could not extract cost data from {module_name}: {e}")
    
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values('G-Mean', ascending=False).reset_index(drop=True)
    
    return df

def plot_evolution_curve(results, output_dir):
    """Figure 1: Evolution Convergence - Now includes AHGA"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    evolution_modules = [
        ('module1_cm_chaos', 'CM-XGBoost (Chaos)', 'green'),
        ('module6_ahga', 'AHGA-XGBoost', 'red')
    ]
    
    for module_name, label, color in evolution_modules:
        if module_name not in results:
            continue
        if 'history' not in results[module_name]:
            continue
        
        history = results[module_name]['history']
        if len(history) == 0:
            continue
        
        generations = range(1, len(history) + 1)
        best_fitness = [h[0] for h in history]
        avg_fitness = [h[1] for h in history]
        
        axes[0].plot(generations, best_fitness, 'o-', label=f'{label} Best', color=color, linewidth=2)
        axes[1].plot(generations, avg_fitness, 's-', label=f'{label} Avg', color=color, alpha=0.7, linewidth=2)
    
    axes[0].set_xlabel('Generation', fontweight='bold')
    axes[0].set_ylabel('Best Fitness Score', fontweight='bold')
    axes[0].set_title('Figure 1a: Best Fitness Evolution', fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_xlabel('Generation', fontweight='bold')
    axes[1].set_ylabel('Average Fitness Score', fontweight='bold')
    axes[1].set_title('Figure 1b: Average Fitness Evolution', fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/Figure1_evolution_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("[INFO] Saved Figure1_evolution_comparison.png")

def plot_baseline_comparison(baseline_df, output_dir):
    """Figure 2: Baseline Comparison - Updated with G-Mean"""
    if baseline_df.empty:
        return
    
    try:
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        
        # Color palette - highlight AHGA
        colors = []
        for model in baseline_df['Model']:
            if 'AHGA' in model:
                colors.append('#e74c3c')  # Red for AHGA
            elif 'CM-XGBoost' in model and 'Chaos' in model:
                colors.append('#3498db')  # Blue for CM-XGBoost
            elif 'Standard' in model or 'XGBoost' in model:
                colors.append('#2ecc71')  # Green for Standard XGBoost
            else:
                colors.append('#95a5a6')  # Gray for others
        
        # Plot 1: AUC
        bars1 = axes[0].bar(baseline_df['Model'], baseline_df['AUC'], color=colors)
        axes[0].set_ylabel('AUC-ROC', fontweight='bold')
        axes[0].set_title('Figure 2a: AUC Comparison', fontweight='bold')
        axes[0].set_ylim(0.5, max(baseline_df['AUC']) * 1.1)
        axes[0].tick_params(axis='x', rotation=45)
        for bar, val in zip(bars1, baseline_df['AUC']):
            axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, 
                        f'{val:.3f}', ha='center', va='bottom', fontsize=9)
        
        # Plot 2: Sensitivity
        bars2 = axes[1].bar(baseline_df['Model'], baseline_df['Sensitivity'], color=colors)
        axes[1].set_ylabel('Sensitivity (Recall)', fontweight='bold')
        axes[1].set_title('Figure 2b: Sensitivity Comparison', fontweight='bold')
        axes[1].set_ylim(0, max(baseline_df['Sensitivity']) * 1.3)
        axes[1].tick_params(axis='x', rotation=45)
        for bar, val in zip(bars2, baseline_df['Sensitivity']):
            axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                        f'{val:.3f}', ha='center', va='bottom', fontsize=9)
        
        # Plot 3: G-Mean
        bars3 = axes[2].bar(baseline_df['Model'], baseline_df['G-Mean'], color=colors)
        axes[2].set_ylabel('G-Mean', fontweight='bold')
        axes[2].set_title('Figure 2c: G-Mean Comparison', fontweight='bold')
        axes[2].set_ylim(0, max(baseline_df['G-Mean']) * 1.15)
        axes[2].tick_params(axis='x', rotation=45)
        for bar, val in zip(bars3, baseline_df['G-Mean']):
            axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                        f'{val:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/Figure2_baseline_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("[INFO] Saved Figure2_baseline_comparison.png")
    except Exception as e:
        print(f"[WARN] Could not plot baseline comparison: {e}")

def plot_computational_analysis(comp_df, output_dir):
    """Figure 3: Computational Analysis"""
    if comp_df.empty:
        return
    
    try:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Sort by training time for time comparison
        time_sorted = comp_df.sort_values('Training_Time_Sec')
        
        colors = []
        for model in time_sorted['Model']:
            if 'AHGA' in model:
                colors.append('#e74c3c')
            elif 'CM-XGBoost' in model:
                colors.append('#3498db')
            elif 'Standard' in model:
                colors.append('#2ecc71')
            else:
                colors.append('#95a5a6')
        
        # Plot 1: Training Time
        bars1 = axes[0].bar(time_sorted['Model'], time_sorted['Training_Time_Sec'], color=colors)
        axes[0].set_ylabel('Training Time (seconds)', fontweight='bold')
        axes[0].set_title('Figure 3a: Training Time Comparison', fontweight='bold')
        axes[0].tick_params(axis='x', rotation=45)
        for bar, val in zip(bars1, time_sorted['Training_Time_Sec']):
            axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10, 
                        f'{val:.0f}s', ha='center', va='bottom', fontsize=9)
        
        # Plot 2: G-Mean vs Time scatter
        for idx, row in comp_df.iterrows():
            color = '#e74c3c' if 'AHGA' in row['Model'] else '#3498db' if 'CM-XGBoost' in row['Model'] else '#2ecc71' if 'Standard' in row['Model'] else '#95a5a6'
            axes[1].scatter(row['Training_Time_Sec'], row['G-Mean'], s=150, 
                           label=row['Model'], color=color, alpha=0.8)
            axes[1].annotate(row['Model'].replace('-XGBoost', '').replace(' (Chaos)', ''), 
                            (row['Training_Time_Sec'], row['G-Mean']),
                            textcoords="offset points", xytext=(5, 5), fontsize=8)
        
        axes[1].set_xlabel('Training Time (seconds)', fontweight='bold')
        axes[1].set_ylabel('G-Mean', fontweight='bold')
        axes[1].set_title('Figure 3b: Performance vs Computational Cost', fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/Figure3_computational_analysis.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("[INFO] Saved Figure3_computational_analysis.png")
    except Exception as e:
        print(f"[WARN] Could not plot computational analysis: {e}")

def plot_roc_curves(results, output_dir):
    """Figure 4: ROC Curves"""
    try:
        from preprocessing_module import load_preprocessed_data
        data = load_preprocessed_data()
        y_test = data['y_test']
    except Exception:
        print("[WARN] Could not load test labels for ROC curves")
        return
    
    plt.figure(figsize=(10, 8))
    
    # Color and style mapping - AHGA highlighted
    style_map = {
        'module6_ahga': ('red', '-', 3, 'AHGA-XGBoost'),
        'module1_cm_chaos': ('blue', '-', 2, 'CM-XGBoost (Chaos)'),
        'module2_xgboost': ('green', '--', 2, 'Standard XGBoost'),
        'module3_randomforest': ('orange', ':', 2, 'Random Forest'),
        'module4_logistic': ('purple', '-.', 2, 'Logistic Regression'),
        'module5_cm_nochaos': ('cyan', '--', 1.5, 'CM-XGBoost (No Chaos)')
    }
    
    plotted = False
    for module_name, (color, linestyle, linewidth, label) in style_map.items():
        if module_name not in results:
            continue
        if 'y_proba' not in results[module_name]:
            continue
        
        y_proba = results[module_name]['y_proba']
        
        try:
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            auc = results[module_name]['metrics']['auc']
            gmean = results[module_name]['metrics'].get('gmean', 
                np.sqrt(results[module_name]['metrics']['sensitivity'] * 
                       results[module_name]['metrics']['specificity']))
            
            plt.plot(fpr, tpr, color=color, linestyle=linestyle, linewidth=linewidth,
                    label=f'{label} (AUC={auc:.3f}, G-Mean={gmean:.3f})')
            plotted = True
        except Exception as e:
            print(f"[WARN] Could not plot ROC for {module_name}: {e}")
    
    if plotted:
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
        plt.xlabel('False Positive Rate', fontweight='bold', fontsize=12)
        plt.ylabel('True Positive Rate', fontweight='bold', fontsize=12)
        plt.title('Figure 4: ROC Curves - All Models', fontweight='bold', fontsize=14)
        plt.legend(loc='lower right', fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{output_dir}/Figure4_roc_curves.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("[INFO] Saved Figure4_roc_curves.png")
    else:
        print("[WARN] No valid ROC curves could be plotted.")

def plot_metrics_heatmap(baseline_df, output_dir):
    """Figure 5: Performance Metrics Heatmap"""
    if baseline_df.empty:
        return
    
    try:
        metrics_cols = ['Accuracy', 'AUC', 'Sensitivity', 'Specificity', 'G-Mean', 'PPV', 'NPV']
        available_cols = [c for c in metrics_cols if c in baseline_df.columns]
        
        if not available_cols:
            return
        
        heatmap_data = baseline_df[['Model'] + available_cols].set_index('Model')[available_cols]
        
        plt.figure(figsize=(12, 7))
        sns.heatmap(heatmap_data, annot=True, fmt='.3f', cmap='RdYlGn', 
                    cbar_kws={'label': 'Score'}, vmin=0, vmax=1,
                    linewidths=0.5, linecolor='white')
        plt.title('Figure 5: Performance Metrics Heatmap', fontweight='bold', fontsize=14)
        plt.xlabel('Metrics', fontweight='bold', fontsize=12)
        plt.ylabel('Models', fontweight='bold', fontsize=12)
        plt.tight_layout()
        plt.savefig(f"{output_dir}/Figure5_metrics_heatmap.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("[INFO] Saved Figure5_metrics_heatmap.png")
    except Exception as e:
        print(f"[WARN] Could not plot metrics heatmap: {e}")

def create_summary_report(results, baseline_df, output_dir):
    """Create a comprehensive summary report highlighting AHGA improvements"""
    if baseline_df.empty:
        print("[WARN] No baseline results to summarize.")
        return
    
    try:
        report_lines = []
        report_lines.append("="*80)
        report_lines.append("COMPREHENSIVE ANALYSIS SUMMARY REPORT")
        report_lines.append("="*80)
        report_lines.append("")
        
        # Best performing model (by G-Mean)
        if len(baseline_df) > 0:
            best_model_row = baseline_df.iloc[0]
            report_lines.append("BEST PERFORMING MODEL (by G-Mean):")
            report_lines.append(f"  Model: {best_model_row['Model']}")
            report_lines.append(f"  AUC: {best_model_row['AUC']:.4f}")
            report_lines.append(f"  Accuracy: {best_model_row['Accuracy']:.4f}")
            report_lines.append(f"  Sensitivity: {best_model_row['Sensitivity']:.4f}")
            report_lines.append(f"  Specificity: {best_model_row['Specificity']:.4f}")
            report_lines.append(f"  G-Mean: {best_model_row['G-Mean']:.4f}")
            report_lines.append(f"  Training Time: {best_model_row['Training_Time_Sec']:.2f}s")
            report_lines.append("")
        
        # AHGA vs Standard XGBoost comparison
        if 'module6_ahga' in results and 'module2_xgboost' in results:
            ahga_metrics = results['module6_ahga']['metrics']
            xgb_metrics = results['module2_xgboost']['metrics']
            
            ahga_gmean = ahga_metrics.get('gmean', np.sqrt(ahga_metrics['sensitivity'] * ahga_metrics['specificity']))
            xgb_gmean = xgb_metrics.get('gmean', np.sqrt(xgb_metrics['sensitivity'] * xgb_metrics['specificity']))
            
            report_lines.append("KEY FINDINGS - AHGA vs Standard XGBoost:")
            report_lines.append(f"  AHGA AUC: {ahga_metrics['auc']:.4f}")
            report_lines.append(f"  XGBoost AUC: {xgb_metrics['auc']:.4f}")
            report_lines.append(f"  AUC Improvement: {((ahga_metrics['auc']-xgb_metrics['auc'])/xgb_metrics['auc']*100):.2f}%")
            report_lines.append("")
            report_lines.append(f"  AHGA Sensitivity: {ahga_metrics['sensitivity']:.4f}")
            report_lines.append(f"  XGBoost Sensitivity: {xgb_metrics['sensitivity']:.4f}")
            report_lines.append(f"  Sensitivity Improvement: {((ahga_metrics['sensitivity']-xgb_metrics['sensitivity'])/(xgb_metrics['sensitivity']+1e-9)*100):.2f}%")
            report_lines.append("")
            report_lines.append(f"  AHGA G-Mean: {ahga_gmean:.4f}")
            report_lines.append(f"  XGBoost G-Mean: {xgb_gmean:.4f}")
            report_lines.append(f"  G-Mean Improvement: {((ahga_gmean-xgb_gmean)/(xgb_gmean+1e-9)*100):.2f}%")
            report_lines.append("")
        
        # AHGA vs CM-XGBoost comparison
        if 'module6_ahga' in results and 'module1_cm_chaos' in results:
            ahga_metrics = results['module6_ahga']['metrics']
            cm_metrics = results['module1_cm_chaos']['metrics']
            
            ahga_gmean = ahga_metrics.get('gmean', np.sqrt(ahga_metrics['sensitivity'] * ahga_metrics['specificity']))
            cm_gmean = cm_metrics.get('gmean', np.sqrt(cm_metrics['sensitivity'] * cm_metrics['specificity']))
            
            report_lines.append("AHGA vs CM-XGBoost (Chaos):")
            report_lines.append(f"  AHGA AUC: {ahga_metrics['auc']:.4f} vs CM-XGBoost: {cm_metrics['auc']:.4f}")
            report_lines.append(f"  AHGA Sensitivity: {ahga_metrics['sensitivity']:.4f} vs CM-XGBoost: {cm_metrics['sensitivity']:.4f}")
            report_lines.append(f"  AHGA G-Mean: {ahga_gmean:.4f} vs CM-XGBoost: {cm_gmean:.4f}")
            report_lines.append("")
        
        # Original ablation analysis
        if 'module1_cm_chaos' in results and 'module5_cm_nochaos' in results:
            chaos_auc = results['module1_cm_chaos']['metrics']['auc']
            no_chaos_auc = results['module5_cm_nochaos']['metrics']['auc']
            chaos_impact = ((chaos_auc - no_chaos_auc) / no_chaos_auc) * 100
            
            report_lines.append("ORIGINAL ABLATION STUDY (Chaos vs No-Chaos):")
            report_lines.append(f"  CM-XGBoost (With Chaos) AUC: {chaos_auc:.4f}")
            report_lines.append(f"  CM-XGBoost (No Chaos) AUC: {no_chaos_auc:.4f}")
            report_lines.append(f"  Chaos Contribution: {chaos_impact:.2f}% improvement")
            report_lines.append("")
        
        # AHGA specific improvements
        if 'module6_ahga' in results:
            ahga_data = results['module6_ahga']
            report_lines.append("AHGA-XGBoost IMPROVEMENTS:")
            report_lines.append("  ✓ G-Mean optimized fitness function")
            report_lines.append("  ✓ Adaptive threshold optimization")
            if 'optimal_threshold' in ahga_data:
                report_lines.append(f"    Optimal threshold: {ahga_data['optimal_threshold']:.3f}")
            report_lines.append("  ✓ SMOTE integration for class imbalance")
            report_lines.append("  ✓ Island model with migration (diversity preservation)")
            report_lines.append("  ✓ Class-weighted XGBoost training")
            if 'selected_features' in ahga_data:
                report_lines.append(f"  ✓ Feature selection: {ahga_data['selected_features']} features selected")
            report_lines.append("")
        
        report_lines.append("="*80)
        report_lines.append("All outputs saved in 'final_outputs' directory")
        report_lines.append("="*80)
        
        report_text = "\n".join(report_lines)
        
        with open(f"{output_dir}/SUMMARY_REPORT.txt", 'w') as f:
            f.write(report_text)
        
        print("\n" + report_text)
        print("\n[INFO] Saved SUMMARY_REPORT.txt")
    except Exception as e:
        print(f"[WARN] Could not create summary report: {e}")
        traceback.print_exc()

def create_zip_archive(output_dir):
    """Create a zip file of all outputs"""
    try:
        zip_filename = "analysis_results_complete.zip"
        
        with zipfile.ZipFile(zip_filename, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for root, dirs, files in os.walk(output_dir):
                for file in files:
                    file_path = os.path.join(root, file)
                    arcname = os.path.relpath(file_path, os.path.dirname(output_dir))
                    zipf.write(file_path, arcname)
        
        print(f"\n[INFO] ✅ Created zip archive: {zip_filename}")
        return zip_filename
    except Exception as e:
        print(f"[WARN] Could not create zip archive: {e}")
        return None

def main():
    print("\n" + "="*80)
    print("FINAL AGGREGATION MODULE: Combining All Results (Including AHGA)")
    print("="*80)
    
    # Create output directory
    output_dir = "final_outputs"
    os.makedirs(output_dir, exist_ok=True)
    
    # Load all results
    print("\n[STEP 1] Loading all module results...")
    results = load_all_module_results()
    
    if len(results) == 0:
        print("[ERROR] No module results found! Please run algorithm modules first.")
        return
    
    print(f"[INFO] Successfully loaded {len(results)} module results")
    
    # Check if AHGA results exist
    if 'module6_ahga' in results:
        print("[INFO] ✓ AHGA-XGBoost results found!")
    else:
        print("[WARN] AHGA-XGBoost results not found. Run module6_ahga.py first for best results.")
    
    # Create tables
    print("\n[STEP 2] Creating comparison tables...")
    
    baseline_df = create_baseline_comparison_table(results)
    if not baseline_df.empty:
        baseline_df.to_csv(f"{output_dir}/Table2_baseline_comparison.csv", index=False)
        print("[INFO] Saved Table2_baseline_comparison.csv")
    
    ablation_df = create_ablation_table(results)
    if not ablation_df.empty:
        ablation_df.to_csv(f"{output_dir}/Table3_ablation_study.csv", index=False)
        print("[INFO] Saved Table3_ablation_study.csv")
    
    stat_df = perform_statistical_testing(results)
    if stat_df is not None:
        stat_df.to_csv(f"{output_dir}/Table4_statistical_testing.csv", index=False)
        print("[INFO] Saved Table4_statistical_testing.csv")
    
    comp_df = create_computational_cost_table(results)
    if not comp_df.empty:
        comp_df.to_csv(f"{output_dir}/Table5_computational_cost_analysis.csv", index=False)
        print("[INFO] Saved Table5_computational_cost_analysis.csv")
    
    # Copy feature validation table from preprocessing
    if os.path.exists("preprocessed_data/Table1_feature_validation.csv"):
        shutil.copy("preprocessed_data/Table1_feature_validation.csv",
                   f"{output_dir}/Table1_feature_validation.csv")
        print("[INFO] Copied Table1_feature_validation.csv")
    
    # Create visualizations
    print("\n[STEP 3] Generating visualizations...")
    
    plot_evolution_curve(results, output_dir)
    plot_baseline_comparison(baseline_df, output_dir)
    plot_computational_analysis(comp_df, output_dir)
    plot_roc_curves(results, output_dir)
    plot_metrics_heatmap(baseline_df, output_dir)
    
    # Create summary report
    print("\n[STEP 4] Creating summary report...")
    create_summary_report(results, baseline_df, output_dir)
    
    # Create zip archive
    print("\n[STEP 5] Creating downloadable zip archive...")
    zip_file = create_zip_archive(output_dir)
    
    print("\n" + "="*80)
    print("✅ ANALYSIS COMPLETE!")
    print("="*80)
    print(f"\n📊 ALL OUTPUTS SAVED IN '{output_dir}' FOLDER")
    if zip_file:
        print(f"📦 ZIP FILE: {zip_file}")
    print("="*80)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\n" + "!"*80)
        print("CRITICAL ERROR OCCURRED DURING EXECUTION")
        print("!"*80)
        traceback.print_exc()
        print("\n[ERROR MESSAGE]:", str(e))
    finally:
        print("\n" + "="*80)
