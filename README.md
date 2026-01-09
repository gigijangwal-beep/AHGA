# Asthma Prediction Framework - Getting Started

## Step 1: Download Datasets

### BRFSS 2014 (Pipeline A - CM-XGBoost)

1. Go to: **https://www.cdc.gov/brfss/annual_data/annual_2014.html**
2. Download: `2014 BRFSS Data (SAS Transport Format) [ZIP – 69 MB]`
3. Extract to get: `LLCP2014.XPT`
4. Convert to `test.csv` or contact Tarun @whatsapp9465230898 to receive file via whats app

### BRFSS 2024 (Pipeline B - AHGA-XGBoost)

1. Go to: **https://www.cdc.gov/brfss/annual_data/annual_2024.html**
2. Download: `LLCP2024XPT.ZIP`
3. Extract to get: `LLCP2024.XPT`
4. Place in project root directory

---

## Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Step 3: Run Pipeline

| Dataset | Command | Details |
|---------|---------|---------|
| BRFSS 2014 | `python run_all.py` | See [README1.md](README1.md) |
| BRFSS 2024 | `python run_all_brfss2024.py` | See [README_BRFSS2024.md](README_BRFSS2024.md) |

---

## Project Structure

```
├── BRFSS Data (You Provide)
│   ├── LLCP2014.XPT / test.csv    # For Pipeline A
│   └── LLCP2024.XPT               # For Pipeline B
│
├── Preprocessing
│   ├── preprocessing_module.py         # Pipeline A
│   └── preprocessing_module_brfss2024.py # Pipeline B
│
├── Algorithm Modules
│   ├── module1_cm_chaos.py        # CM-XGBoost (Chaos)
│   ├── module2_xgboost.py         # Standard XGBoost
│   ├── module3_randomforest.py    # Random Forest
│   ├── module4_logistic.py        # Logistic Regression
│   ├── module5_cm_nochaos.py      # CM-XGBoost (No Chaos)
│   └── module6_ahga_xgboost.py    # AHGA-XGBoost
│
├── Orchestration
│   ├── run_all.py                 # Pipeline A
│   └── run_all_brfss2024.py       # Pipeline B
│
└── Outputs (Generated)
    ├── preprocessed_data/
    ├── module_outputs/
    └── final_outputs/
```


---

## Next Steps

- **Pipeline A (BRFSS 2014):** Read [README1.md](README1.md)
- **Pipeline B (BRFSS 2024):** Read [README_BRFSS2024.md](README_BRFSS2024.md)
- **Execution Flow:** See [EXECUTION_DIAGRAM.txt](EXECUTION_DIAGRAM.txt)

---

**Contact:** Tarun | tjangwal@gmail.com | tarun.24044@lpu.co.in
