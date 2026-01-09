# AHGA-XGBoost: BRFSS 2024 Asthma Prediction

## Overview

This repository contains the complete implementation of **AHGA-XGBoost** (Advanced Hybrid Genetic Algorithm with G-Mean Optimization) for asthma prediction using BRFSS 2024 survey data.

## Quick Start

### 1. Setup Environment

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements_brfss2024.txt
```

### 2. Prepare Data

Place your `LLCP2024.XPT` file in the same directory as the scripts.

**Data Download:**
- Go to: https://www.cdc.gov/brfss/annual_data/annual_2024.html
- Download: `LLCP2024XPT.zip`
- Extract to get: `LLCP2024.XPT`

### 3. Run the Pipeline

```bash
# Full pipeline (preprocessing + all models + aggregation)
python run_all_brfss2024.py

# Or specify custom data path
python run_all_brfss2024.py /path/to/LLCP2024.XPT
```

### 4. Run Individual Components

```bash
# Preprocessing only
python preprocessing_module_brfss2024.py LLCP2024.XPT

# AHGA-XGBoost only (requires preprocessed data)
python module6_ahga_xgboost.py
```

## File Structure

```
.
├── LLCP2024.XPT                      # BRFSS 2024 data (you provide)
├── preprocessing_module_brfss2024.py  # Data preprocessing
├── module6_ahga_xgboost.py           # AHGA-XGBoost implementation
├── run_all_brfss2024.py              # Master execution script
├── requirements_brfss2024.txt         # Python dependencies
│
├── preprocessed_data/                 # Generated after preprocessing
│   ├── preprocessed_data.pkl
│   └── Table1_feature_validation.csv
│
└── module_outputs/                    # Generated after running models
    ├── module2_xgboost_metrics.csv
    ├── module3_randomforest_metrics.csv
    ├── module4_logistic_metrics.csv
    ├── module5_cm_nochaos_metrics.csv
    ├── module6_ahga_metrics.csv
    ├── module6_ahga_evolution_history.csv
    └── Table2_baseline_comparison.csv
```

## AHGA-XGBoost Configuration

Key parameters in `module6_ahga_xgboost.py`:

```python
AHGAXGBoostOptimizer(
    n_islands=3,              # Number of parallel islands
    n_individuals_per_island=10,  # Population per island
    n_generations=15,         # Evolution generations
    crossover_rate=0.8,       # Crossover probability
    mutation_rate_init=0.1,   # Initial mutation rate
    mutation_rate_final=0.01, # Final mutation rate
    migration_threshold=0.7,  # Chaotic migration trigger
    use_smote=True,           # Apply SMOTE balancing
    cv_folds=5,               # Cross-validation folds
    fitness_alpha=0.5,        # G-Mean weight
    fitness_beta=0.3,         # AUC weight
    fitness_gamma=0.2         # Sensitivity weight
)
```

## Feature Selection

The preprocessing module automatically selects features based on:
- Chi-square test for categorical features (p < 0.05, Cramér's V ≥ 0.05)
- ANOVA for continuous features (p < 0.05, Cohen's d ≥ 0.10)

Top predictors typically include:
1. COPD diagnosis (CHCCOPD3)
2. General health (GENHLTH)
3. Age category (_AGEG5YR)
4. BMI category (_BMI5CAT)
5. Income level (INCOME3)

## Citation

If you use this code, please cite:

```
@article{
  title={AHGA-XGBoost: An Advanced Hybrid Genetic Algorithm with G-Mean 
         Optimization for Imbalanced Asthma Prediction Using BRFSS Survey Data},
  author={[Tarun]},

}
```

## Troubleshooting

### Memory Issues
If you encounter memory errors with the full BRFSS dataset:

```python
# In preprocessing_module_brfss2024.py, add:
import gc
gc.collect()

# Or limit features to reduce memory:
use_predefined_features=True  # Uses curated feature list
```

### XPT File Reading Issues
If `pandas.read_sas()` is slow or fails:

```bash
# Install pyreadstat for faster XPT reading
pip install pyreadstat
```

### GPU Acceleration (Optional)
For faster XGBoost training:

```bash
# Install GPU-enabled XGBoost
pip install xgboost --upgrade
```

Then in the code, add to XGBoost parameters:
```python
'tree_method': 'gpu_hist',
'device': 'cuda'
```



## Contact

For questions or issues, please open a GitHub issue or contact [tjangwal@gmail.com, tarun.24044@lpu.co.in].

## License

[For license contact undesigned]

## Contact

Tarun
tjangwal@gmail.com, tarun.24044@lpu.co.in
9465230898

---

**Last Updated**: 2025
**Version**: 1.0.0
