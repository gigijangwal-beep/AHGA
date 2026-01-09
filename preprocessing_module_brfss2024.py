"""
Preprocessing Module for BRFSS 2024 Data
Updated to read XPT (SAS Transport) format directly
Supports asthma prediction with proper variable mapping
"""
import os
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from scipy.stats import chi2_contingency, f_oneway
import pickle

np.random.seed(42)

# =============================================================================
# BRFSS 2024 VARIABLE CONFIGURATION
# =============================================================================

# Target variable for asthma prediction
TARGET_VARIABLE = '_ASTHMS1'  # Computed asthma status (1=Current, 2=Former, 3=Never)

# Alternative target if above not available
ALT_TARGET = 'ASTHMA3'  # Ever told had asthma (1=Yes, 2=No)

# Key feature variables for asthma prediction (BRFSS 2024)
BRFSS_2024_FEATURES = {
    # Demographics
    'demographics': [
        '_AGEG5YR',   # Age categories
        'SEX1',       # Sex (1=Male, 2=Female) - renamed from SEX
        '_RACE',      # Race/Ethnicity
        'EDUCA',      # Education level
        'MARITAL',    # Marital status
        'INCOME3',    # Income level (renamed from INCOME2)
        'EMPLOY1',    # Employment status
        'VETERAN3',   # Veteran status
        'CHILDREN',   # Number of children
        'NUMADULT',   # Number of adults in household
    ],
    
    # Health behaviors
    'health_behaviors': [
        '_SMOKER3',   # Smoking status
        'SMOKDAY2',   # Frequency of smoking
        '_RFSMOK3',   # Current smoker
        'ALCDAY4',    # Alcohol consumption
        '_RFDRHV8',   # Heavy drinking (renamed)
        '_BMI5CAT',   # BMI category
        '_TOTINDA',   # Physical activity
        'EXERANY2',   # Exercise in past 30 days
        'SLEPTIM1',   # Sleep time
        'SEATBELT',   # Seatbelt use
    ],
    
    # Comorbidities (key predictors for asthma)
    'comorbidities': [
        'CHCCOPD3',   # COPD diagnosis (KEY PREDICTOR)
        'DIABETE4',   # Diabetes
        'CVDINFR4',   # Heart attack
        'CVDCRHD4',   # Coronary heart disease
        'CVDSTRK3',   # Stroke
        'HAVARTH4',   # Arthritis (renamed)
        'ADDEPEV3',   # Depression
        'CHCKDNY2',   # Kidney disease
        'CHCOCNC1',   # Cancer (other)
        'CHCSCNC1',   # Skin cancer
        'MENTHLTH',   # Mental health days
        'PHYSHLTH',   # Physical health days
        'POORHLTH',   # Poor health days
    ],
    
    # Healthcare access
    'healthcare': [
        'HLTHPLN1',   # Health plan coverage (renamed)
        'PERSDOC3',   # Personal doctor
        'MEDCOST1',   # Could not afford doctor
        'CHECKUP1',   # Last checkup
        'FLUSHOT7',   # Flu shot
        'PNEUVAC4',   # Pneumonia vaccine
        'TETESSION', # Tetanus shot
    ],
    
    # Functional/General health
    'functional': [
        'GENHLTH',    # General health (KEY PREDICTOR)
        'DIFFWALK',   # Difficulty walking
        'DIFFDRES',   # Difficulty dressing
        'DIFFALON',   # Difficulty doing errands alone
        'BLIND',      # Blindness
        'DECIDE',     # Difficulty concentrating
        'USEEQUIP',   # Use special equipment
        '_RFHLTH',    # Good health indicator
        'QLACTLM3',   # Activity limitation
        'LMTACT3',    # Limited activities
    ],
}

# All features flattened
ALL_FEATURES = []
for category in BRFSS_2024_FEATURES.values():
    ALL_FEATURES.extend(category)


class BRFSS2024Preprocessor:
    """
    Preprocessor for BRFSS 2024 XPT data files
    Optimized for asthma prediction
    """
    
    def __init__(self, xpt_path="LLCP2024.XPT", use_predefined_features=True):
        """
        Initialize preprocessor
        
        Args:
            xpt_path: Path to BRFSS 2024 XPT file
            use_predefined_features: If True, use curated feature list; else auto-detect
        """
        self.xpt_path = xpt_path
        self.use_predefined_features = use_predefined_features
        self.df = None
        self.target_col = None
        self.cat_cols = []
        self.num_cols = []
        self.preprocessor = None
        self.X_train = None
        self.X_val = None
        self.X_test = None
        self.y_train = None
        self.y_val = None
        self.y_test = None
        self.X_train_transformed = None
        self.X_val_transformed = None
        self.X_test_transformed = None
        self.fv_df = None
        self.cat_keep = []
        self.num_keep = []
        
    def load_xpt_data(self):
        """Load BRFSS XPT file"""
        print(f"[INFO] Loading BRFSS 2024 data from {self.xpt_path}...")
        print("[INFO] This may take a few minutes for large files...")
        
        try:
            # Try using pandas read_sas (works without pyreadstat)
            self.df = pd.read_sas(self.xpt_path, format='xport', encoding='latin1')
            print(f"[INFO] Loaded successfully using pandas.read_sas()")
        except Exception as e:
            print(f"[WARN] pandas.read_sas failed: {e}")
            try:
                # Try pyreadstat if available
                import pyreadstat
                self.df, meta = pyreadstat.read_xport(self.xpt_path)
                print(f"[INFO] Loaded successfully using pyreadstat")
            except ImportError:
                print("[ERROR] Please install pyreadstat: pip install pyreadstat")
                raise
        
        print(f"[INFO] Dataset shape: {self.df.shape}")
        print(f"[INFO] Total columns: {len(self.df.columns)}")
        print(f"[INFO] Memory usage: {self.df.memory_usage(deep=True).sum() / 1e9:.2f} GB")
        
        # Convert column names to uppercase for consistency
        self.df.columns = self.df.columns.str.upper()
        
        return self.df
    
    def select_features(self):
        """Select relevant features for asthma prediction"""
        print("\n[INFO] Selecting features for asthma prediction...")
        
        available_cols = set(self.df.columns)
        
        if self.use_predefined_features:
            # Use predefined feature list
            selected_features = []
            missing_features = []
            
            for feat in ALL_FEATURES:
                if feat.upper() in available_cols:
                    selected_features.append(feat.upper())
                else:
                    missing_features.append(feat)
            
            print(f"[INFO] Found {len(selected_features)} of {len(ALL_FEATURES)} predefined features")
            if missing_features:
                print(f"[INFO] Missing features: {missing_features[:10]}...")  # Show first 10
        else:
            # Auto-select all non-weight columns
            weight_cols = [c for c in available_cols if 'WT' in c or 'WEIGHT' in c or 'STSTR' in c or 'PSU' in c]
            selected_features = [c for c in available_cols if c not in weight_cols]
            print(f"[INFO] Auto-selected {len(selected_features)} features")
        
        # Ensure target variable is included
        target_found = False
        for target in [TARGET_VARIABLE.upper(), ALT_TARGET.upper(), 'ASTHMA3', '_ASTHMS1', 'ASTHMST']:
            if target in available_cols:
                self.target_col = target
                target_found = True
                print(f"[INFO] Target variable found: {self.target_col}")
                break
        
        if not target_found:
            # Search for any asthma-related column
            asthma_cols = [c for c in available_cols if 'ASTHM' in c.upper()]
            if asthma_cols:
                self.target_col = asthma_cols[0]
                print(f"[INFO] Using asthma column: {self.target_col}")
            else:
                raise ValueError("No asthma target variable found in dataset!")
        
        # Keep only selected features + target
        if self.target_col not in selected_features:
            selected_features.append(self.target_col)
        
        self.df = self.df[[c for c in selected_features if c in self.df.columns]]
        print(f"[INFO] Final feature count: {len(self.df.columns)}")
        
        return self.df
    
    def process_target_variable(self):
        """Process asthma target variable into binary format"""
        print(f"\n[INFO] Processing target variable: {self.target_col}")
        print(f"[INFO] Original value counts:\n{self.df[self.target_col].value_counts()}")
        
        # Handle different target variable formats
        if self.target_col == '_ASTHMS1':
            # _ASTHMS1: 1=Current, 2=Former, 3=Never
            # Convert to binary: 1=Has/Had asthma (1,2), 0=Never (3)
            self.df[self.target_col] = self.df[self.target_col].map({
                1: 1,  # Current asthma -> Positive
                2: 1,  # Former asthma -> Positive (had asthma)
                3: 0,  # Never -> Negative
            })
        elif self.target_col in ['ASTHMA3', 'ASTHNOW']:
            # ASTHMA3: 1=Yes, 2=No, 7=Don't know, 9=Refused
            self.df[self.target_col] = self.df[self.target_col].map({
                1: 1,  # Yes -> Positive
                2: 0,  # No -> Negative
            })
        else:
            # Generic handling for other formats
            unique_vals = self.df[self.target_col].dropna().unique()
            if set(unique_vals).issubset({1, 2}):
                # 1=Yes, 2=No format
                self.df[self.target_col] = (self.df[self.target_col] == 1).astype(float)
            elif set(unique_vals).issubset({0, 1}):
                # Already binary
                pass
            else:
                # Map to binary based on values
                self.df[self.target_col] = self.df[self.target_col].apply(
                    lambda x: 1 if x == 1 else (0 if x in [2, 3] else np.nan)
                )
        
        # Drop rows with missing target
        before = len(self.df)
        self.df = self.df.dropna(subset=[self.target_col])
        after = len(self.df)
        print(f"[INFO] Dropped {before - after} rows with missing target values")
        
        # Convert to int
        self.df[self.target_col] = self.df[self.target_col].astype(int)
        
        print(f"[INFO] Final target distribution:\n{self.df[self.target_col].value_counts()}")
        
        # Calculate class imbalance
        class_counts = self.df[self.target_col].value_counts()
        imbalance_ratio = class_counts[0] / class_counts[1] if 1 in class_counts.index else np.inf
        print(f"[INFO] Class imbalance ratio: {imbalance_ratio:.2f}:1")
        
        return self.df
    
    def clean_features(self):
        """Clean and prepare feature columns"""
        print("\n[INFO] Cleaning feature columns...")
        
        feature_cols = [c for c in self.df.columns if c != self.target_col]
        
        for col in feature_cols:
            # Replace BRFSS special codes with NaN
            # 7=Don't know, 9=Refused, 77=Don't know, 99=Refused, etc.
            special_codes = [7, 9, 77, 99, 777, 999, 7777, 9999, 88, 98]
            self.df[col] = self.df[col].replace(special_codes, np.nan)
            
            # Replace infinite values
            self.df[col] = self.df[col].replace([np.inf, -np.inf], np.nan)
        
        # Drop columns with >50% missing values
        missing_pct = self.df[feature_cols].isnull().mean()
        high_missing = missing_pct[missing_pct > 0.5].index.tolist()
        if high_missing:
            print(f"[INFO] Dropping {len(high_missing)} columns with >50% missing values")
            self.df = self.df.drop(columns=high_missing)
        
        # Drop constant columns
        feature_cols = [c for c in self.df.columns if c != self.target_col]
        constant_cols = [c for c in feature_cols if self.df[c].nunique(dropna=True) <= 1]
        if constant_cols:
            print(f"[INFO] Dropping {len(constant_cols)} constant columns")
            self.df = self.df.drop(columns=constant_cols)
        
        print(f"[INFO] Features after cleaning: {len(self.df.columns) - 1}")
        return self.df
    
    def split_numeric_categorical(self):
        """Identify numeric vs categorical features"""
        feature_cols = [c for c in self.df.columns if c != self.target_col]
        
        self.cat_cols = []
        self.num_cols = []
        
        for col in feature_cols:
            n_unique = self.df[col].nunique(dropna=True)
            
            if pd.api.types.is_numeric_dtype(self.df[col]):
                if n_unique > 15:
                    self.num_cols.append(col)
                else:
                    self.cat_cols.append(col)
            else:
                self.cat_cols.append(col)
        
        print(f"[INFO] Categorical features: {len(self.cat_cols)}")
        print(f"[INFO] Numeric features: {len(self.num_cols)}")
        
        return self.cat_cols, self.num_cols
    
    def cramers_v(self, confusion_matrix):
        """Calculate Cramér's V for categorical variables"""
        chi2 = chi2_contingency(confusion_matrix)[0]
        n = confusion_matrix.sum().sum()
        r, k = confusion_matrix.shape
        return np.sqrt(chi2 / (n * (min(r - 1, k - 1) + 1e-9)))
    
    def feature_validation(self):
        """Statistical feature selection using Chi-square and ANOVA"""
        print("\n[INFO] Performing statistical feature validation...")
        
        rows = []
        train_data = pd.concat([self.X_train, self.y_train], axis=1)
        y = train_data[self.target_col].values
        
        # Categorical features - Chi-square test
        for col in self.cat_cols:
            try:
                ct = pd.crosstab(train_data[col], train_data[self.target_col])
                if ct.shape[0] < 2 or ct.shape[1] < 2:
                    p_val = 1.0
                    effect = 0.0
                else:
                    chi2, p_val, dof, expected = chi2_contingency(ct)
                    effect = self.cramers_v(ct)
                rows.append({
                    "feature": col,
                    "type": "categorical",
                    "p_value": p_val,
                    "effect_size": effect,
                    "criterion": "Chi-square + Cramér's V",
                })
            except Exception as e:
                rows.append({
                    "feature": col,
                    "type": "categorical",
                    "p_value": 1.0,
                    "effect_size": 0.0,
                    "criterion": "Chi-square + Cramér's V",
                })
        
        # Numeric features - ANOVA
        for col in self.num_cols:
            try:
                x = train_data[col].dropna().values
                y_subset = train_data.loc[train_data[col].notna(), self.target_col].values
                
                group0 = x[y_subset == 0]
                group1 = x[y_subset == 1]
                
                if len(group0) < 2 or len(group1) < 2:
                    p_val = 1.0
                    d = 0.0
                else:
                    f_stat, p_val = f_oneway(group1, group0)
                    m1, m0 = group1.mean(), group0.mean()
                    s1, s0 = group1.std(), group0.std()
                    sp = np.sqrt(((len(group1)-1)*s1**2 + (len(group0)-1)*s0**2) / 
                                max(len(group1)+len(group0)-2, 1))
                    d = np.abs((m1 - m0) / (sp + 1e-9))
                
                rows.append({
                    "feature": col,
                    "type": "continuous",
                    "p_value": p_val,
                    "effect_size": d,
                    "criterion": "ANOVA + Cohen's d",
                })
            except Exception as e:
                rows.append({
                    "feature": col,
                    "type": "continuous",
                    "p_value": 1.0,
                    "effect_size": 0.0,
                    "criterion": "ANOVA + Cohen's d",
                })
        
        self.fv_df = pd.DataFrame(rows)
        
        # Apply selection criteria with relaxed thresholds
        keep_mask = []
        for idx, row in self.fv_df.iterrows():
            if row["type"] == "categorical":
                # Relaxed: p < 0.05 and Cramér's V >= 0.05
                keep = (row["p_value"] < 0.05) and (row["effect_size"] >= 0.05)
            else:
                # Relaxed: p < 0.05 and Cohen's d >= 0.10
                keep = (row["p_value"] < 0.05) and (row["effect_size"] >= 0.10)
            keep_mask.append(keep)
        
        self.fv_df["keep"] = keep_mask
        
        # Sort by effect size
        self.fv_df = self.fv_df.sort_values('effect_size', ascending=False)
        
        print(f"[INFO] Feature validation complete")
        print(f"[INFO] Features kept: {self.fv_df['keep'].sum()} of {len(self.fv_df)}")
        
        # Show top features
        print("\n[INFO] Top 10 features by effect size:")
        print(self.fv_df.head(10)[['feature', 'effect_size', 'p_value', 'keep']].to_string())
        
        return self.fv_df
    
    def build_preprocessor(self):
        """Build sklearn preprocessing pipeline"""
        kept_features = self.fv_df[self.fv_df["keep"]]["feature"].tolist()
        self.cat_keep = [c for c in self.cat_cols if c in kept_features]
        self.num_keep = [c for c in self.num_cols if c in kept_features]
        
        print(f"\n[INFO] Building preprocessor with:")
        print(f"  - Categorical features: {len(self.cat_keep)}")
        print(f"  - Numeric features: {len(self.num_keep)}")
        
        numeric_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ])
        
        self.preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, self.num_keep),
                ("cat", categorical_transformer, self.cat_keep),
            ]
        )
        
        return self.preprocessor
    
    def preprocess_all(self):
        """Main preprocessing pipeline"""
        print("\n" + "="*70)
        print("BRFSS 2024 PREPROCESSING MODULE")
        print("="*70)
        
        # Step 1: Load XPT data
        self.load_xpt_data()
        
        # Step 2: Select features
        self.select_features()
        
        # Step 3: Process target variable
        self.process_target_variable()
        
        # Step 4: Clean features
        self.clean_features()
        
        # Step 5: Split numeric/categorical
        self.split_numeric_categorical()
        
        # Step 6: Initial train/test split
        X = self.df.drop(columns=[self.target_col])
        y = self.df[self.target_col].astype(int)
        
        print(f"\n[INFO] Creating train/val/test splits...")
        X_train_full, self.X_test, y_train_full, self.y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )
        
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_train_full, y_train_full, test_size=0.2, stratify=y_train_full, random_state=42
        )
        
        print(f"  Train: {self.X_train.shape}")
        print(f"  Val: {self.X_val.shape}")
        print(f"  Test: {self.X_test.shape}")
        
        # Step 7: Feature validation
        self.feature_validation()
        
        # Step 8: Filter to validated features only
        print("\n[INFO] Filtering to validated features...")
        selected_cols = self.fv_df[self.fv_df["keep"]]["feature"].tolist()
        
        if len(selected_cols) < 5:
            print("[WARN] Too few features selected, relaxing criteria...")
            # Take top 30 by effect size
            selected_cols = self.fv_df.nlargest(30, 'effect_size')["feature"].tolist()
        
        selected_cols.append(self.target_col)
        self.df = self.df[[c for c in selected_cols if c in self.df.columns]]
        
        # Step 9: Remove rows with any nulls in selected features
        print("[INFO] Removing rows with missing values...")
        before_rows = len(self.df)
        self.df = self.df.dropna()
        self.df = self.df.drop_duplicates()
        after_rows = len(self.df)
        print(f"[INFO] Rows: {before_rows} -> {after_rows} ({before_rows - after_rows} removed)")
        
        # Step 10: Re-create splits on clean data
        X = self.df.drop(columns=[self.target_col])
        y = self.df[self.target_col].astype(int)
        
        X_train_full, self.X_test, y_train_full, self.y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )
        
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_train_full, y_train_full, test_size=0.2, stratify=y_train_full, random_state=42
        )
        
        print(f"\n[INFO] Final splits after cleaning:")
        print(f"  Train: {self.X_train.shape}")
        print(f"  Val: {self.X_val.shape}")
        print(f"  Test: {self.X_test.shape}")
        
        # Step 11: Update column lists
        self.cat_cols = [c for c in self.cat_cols if c in X.columns]
        self.num_cols = [c for c in self.num_cols if c in X.columns]
        
        # Step 12: Build preprocessor
        self.build_preprocessor()
        
        # Step 13: Transform data
        print("\n[INFO] Transforming data...")
        self.X_train_transformed = self.preprocessor.fit_transform(self.X_train)
        self.X_val_transformed = self.preprocessor.transform(self.X_val)
        self.X_test_transformed = self.preprocessor.transform(self.X_test)
        
        print(f"[INFO] Transformed feature space: {self.X_train_transformed.shape}")
        
        # Calculate class statistics
        train_pos = (self.y_train == 1).sum()
        train_neg = (self.y_train == 0).sum()
        test_pos = (self.y_test == 1).sum()
        test_neg = (self.y_test == 0).sum()
        
        print("\n" + "="*70)
        print("PREPROCESSING COMPLETE")
        print("="*70)
        print(f"Training samples: {len(self.y_train)} (Pos: {train_pos}, Neg: {train_neg})")
        print(f"Test samples: {len(self.y_test)} (Pos: {test_pos}, Neg: {test_neg})")
        print(f"Class imbalance ratio: {train_neg/train_pos:.2f}:1")
        print(f"Feature dimensions: {self.X_train_transformed.shape[1]}")
        print("="*70)
        
        return self
    
    def save_preprocessed_data(self, output_dir="preprocessed_data"):
        """Save all preprocessed data for algorithm modules"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Get feature names
        feature_names_list = None
        if hasattr(self.preprocessor, 'get_feature_names_out'):
            try:
                feature_names_list = self.preprocessor.get_feature_names_out().tolist()
            except:
                pass
        
        data_package = {
            'X_train_transformed': self.X_train_transformed,
            'X_val_transformed': self.X_val_transformed,
            'X_test_transformed': self.X_test_transformed,
            'y_train': self.y_train.values,
            'y_val': self.y_val.values,
            'y_test': self.y_test.values,
            'feature_names': feature_names_list,
            'target_col': self.target_col,
            'cat_cols': self.cat_cols,
            'num_cols': self.num_cols,
            'cat_keep': self.cat_keep,
            'num_keep': self.num_keep,
            'fv_df': self.fv_df,
            'dataset_info': {
                'source': 'BRFSS 2024',
                'total_samples': len(self.y_train) + len(self.y_val) + len(self.y_test),
                'n_features_original': len(ALL_FEATURES),
                'n_features_selected': len(self.cat_keep) + len(self.num_keep),
                'n_features_transformed': self.X_train_transformed.shape[1],
                'class_ratio': (self.y_train == 0).sum() / (self.y_train == 1).sum()
            }
        }
        
        with open(f"{output_dir}/preprocessed_data.pkl", 'wb') as f:
            pickle.dump(data_package, f)
        
        # Save feature validation table
        self.fv_df.to_csv(f"{output_dir}/Table1_feature_validation.csv", index=False)
        
        print(f"\n[INFO] ✅ Preprocessed data saved to {output_dir}/")
        print(f"[INFO] Files created:")
        print(f"  - preprocessed_data.pkl")
        print(f"  - Table1_feature_validation.csv")
        
        return data_package


def load_preprocessed_data(data_dir="preprocessed_data"):
    """Load preprocessed data for algorithm modules"""
    with open(f"{data_dir}/preprocessed_data.pkl", 'rb') as f:
        data_package = pickle.load(f)
    return data_package


# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    import sys
    
    # Default path - modify as needed
    xpt_path = "LLCP2024.XPT"
    
    # Check command line arguments
    if len(sys.argv) > 1:
        xpt_path = sys.argv[1]
    
    # Check if file exists
    if not os.path.exists(xpt_path):
        print(f"[ERROR] File not found: {xpt_path}")
        print("[INFO] Please provide the path to LLCP2024.XPT as argument:")
        print("       python preprocessing_module_brfss2024.py path/to/LLCP2024.XPT")
        sys.exit(1)
    
    # Run preprocessing
    preprocessor = BRFSS2024Preprocessor(xpt_path=xpt_path)
    preprocessor.preprocess_all()
    preprocessor.save_preprocessed_data()
    
    print("\n[INFO] ✅ Preprocessing complete!")
    print("[INFO] You can now run the algorithm modules.")
