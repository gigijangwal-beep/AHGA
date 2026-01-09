# Modular Machine Learning Analysis Framework

## Overview

This framework divides a comprehensive machine learning analysis into independent, parallelizable modules. Each module can run independently after preprocessing, making it ideal for distributed computing or parallel execution.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                  PREPROCESSING MODULE                    │
│              (preprocessing_module.py)                   │
│  - Data loading & cleaning                               │
│  - Feature validation                                    │
│  - Train/Val/Test splits                                 │
│  - Saves: preprocessed_data/                             │
└─────────────────────┬───────────────────────────────────┘
                      │
        ┌─────────────┴─────────────┐
        │  Preprocessed Data Ready  │
        └─────────────┬─────────────┘
                      │
    ┌─────────────────┼─────────────────┐
    │                 │                 │
    ▼                 ▼                 ▼
┌────────┐      ┌────────┐      ┌────────┐
│Module 1│      │Module 2│  ... │Module 5│  (Run in Parallel)
└───┬────┘      └───┬────┘      └───┬────┘
    │               │               │
    └───────────────┼───────────────┘
                    │
    ┌───────────────▼───────────────┐
    │    module_outputs/*.pkl       │  (Individual Results)
    └───────────────┬───────────────┘
                    │
    ┌───────────────▼───────────────┐
    │    FINAL AGGREGATION MODULE    │
    │   (final_aggregation.py)       │
    │   - Combines all results       │
    │   - Generates tables           │
    │   - Creates visualizations     │
    │   - Produces zip archive       │
    └───────────────┬───────────────┘
                    │
    ┌───────────────▼───────────────┐
    │    final_outputs/             │
    │    analysis_results.zip       │
    └───────────────────────────────┘
```

## Modules

### Preprocessing Module
**File**: `preprocessing_module.py`
**Purpose**: Prepare data for all algorithm modules
**Outputs**: 
- `preprocessed_data/preprocessed_data.pkl`
- `preprocessed_data/Table1_feature_validation.csv`

### Algorithm Modules (Can Run in Parallel)

1. **Module 1**: CM-XGBoost with Chaos (`module1_cm_chaos.py`)
   - Main algorithm with chaotic optimization
   - Outputs: `module_outputs/module1_cm_chaos_*.pkl/csv`

2. **Module 2**: Standard XGBoost (`module2_xgboost.py`)
   - Baseline comparison with GridSearch
   - Outputs: `module_outputs/module2_xgboost_*.pkl/csv`

3. **Module 3**: Random Forest (`module3_randomforest.py`)
   - Baseline comparison with GridSearch
   - Outputs: `module_outputs/module3_randomforest_*.pkl/csv`

4. **Module 4**: Logistic Regression (`module4_logistic.py`)
   - Baseline comparison with GridSearch
   - Outputs: `module_outputs/module4_logistic_*.pkl/csv`

5. **Module 5**: CM-XGBoost without Chaos (`module5_cm_nochaos.py`)
   - Ablation study
   - Outputs: `module_outputs/module5_cm_nochaos_*.pkl/csv`

### Final Aggregation Module
**File**: `final_aggregation.py`
**Purpose**: Combine all results and generate publication-ready outputs
**Outputs**:
- Tables 1-5 (CSV format)
- Figures 1-5 (PNG format, 300 DPI)
- Summary report (TXT)
- Complete ZIP archive

## Installation

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost scipy opendatasets
```

## Usage

### Option 1: Sequential Execution (Recommended for Testing)

Run all modules in sequence:
```bash
python run_all.py
```

This master script will:
1. Run preprocessing
2. Execute all algorithm modules sequentially
3. Aggregate results and generate outputs

### Option 2: Manual Sequential Execution

```bash
# Step 1: Preprocessing
python -c "from preprocessing_module import DataPreprocessor; p = DataPreprocessor(); p.preprocess_all(); p.save_preprocessed_data()"

# Step 2: Run algorithm modules
python module1_cm_chaos.py
python module2_xgboost.py
python module3_randomforest.py
python module4_logistic.py
python module5_cm_nochaos.py

# Step 3: Aggregate results
python final_aggregation.py
```

### Option 3: Parallel Execution (Fastest)

After preprocessing, run modules in parallel:

```bash
# Step 1: Preprocessing
python -c "from preprocessing_module import DataPreprocessor; p = DataPreprocessor(); p.preprocess_all(); p.save_preprocessed_data()"

# Step 2: Run modules in parallel (example using background processes)
python module1_cm_chaos.py &
python module2_xgboost.py &
python module3_randomforest.py &
python module4_logistic.py &
python module5_cm_nochaos.py &

# Wait for all to complete
wait

# Step 3: Aggregate results
python final_aggregation.py
```

For distributed computing (e.g., SLURM, PBS):
```bash
# Submit each module as a separate job
sbatch job_module1.sh
sbatch job_module2.sh
sbatch job_module3.sh
sbatch job_module4.sh
sbatch job_module5.sh

# After all jobs complete, run aggregation
sbatch job_final_aggregation.sh
```

## Input Files Required

Place these files in the working directory:
- `test.csv` - Main dataset
- `Meta Data.xlsx` - Metadata file (optional)

## Output Structure

```
working_directory/
├── preprocessed_data/
│   ├── preprocessed_data.pkl
│   └── Table1_feature_validation.csv
│
├── module_outputs/
│   ├── module1_cm_chaos_results.pkl
│   ├── module1_cm_chaos_metrics.csv
│   ├── module1_cm_evolution_history.csv
│   ├── module2_xgboost_results.pkl
│   ├── module2_xgboost_metrics.csv
│   ├── module3_randomforest_results.pkl
│   ├── module3_randomforest_metrics.csv
│   ├── module4_logistic_results.pkl
│   ├── module4_logistic_metrics.csv
│   ├── module5_cm_nochaos_results.pkl
│   ├── module5_cm_nochaos_metrics.csv
│   └── module5_cm_nochaos_evolution_history.csv
│
├── final_outputs/
│   ├── Table1_feature_validation.csv
│   ├── Table2_baseline_comparison.csv
│   ├── Table3_ablation_study.csv
│   ├── Table4_statistical_testing.csv
│   ├── Table5_computational_cost_analysis.csv
│   ├── Figure1_CM_evolution_curve.png
│   ├── Figure2_baseline_comparison.png
│   ├── Figure3_computational_analysis.png
│   ├── Figure4_roc_curves.png
│   ├── Figure5_metrics_heatmap.png
│   └── SUMMARY_REPORT.txt
│
└── analysis_results_complete.zip (downloadable)
```

## Citation

If you use this framework, please cite research paper
```

```

## License

[For license contact undesigned]

## Contact

Tarun
tjangwal@gmail.com, tarun.24044@lpu.co.in
9465230898

---

**Last Updated**: 2025
**Version**: 1.0.0
