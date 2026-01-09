"""
Preprocessing Module - Shared by all algorithm modules
This module handles all data loading, cleaning, and preprocessing

UPDATED: Added data leakage prevention and class imbalance handling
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
# LEAKAGE PREVENTION: Features that directly encode the target variable
# =============================================================================
# These BRFSS computed variables are derived from ASTHMA3 and must be excluded
LEAKED_FEATURES = [
    # Primary asthma status variables - DIRECT LEAKAGE (derived from ASTHMA3)
    'X_LTASTH1',    # "Lifetime Asthma" - Computed: Adults ever told they have asthma
    'X_CASTHM1',    # "Current Asthma" - Computed: Adults who currently have asthma  
    'X_ASTHMS1',    # "Asthma Status" - Computed: Asthma status categories
    'ASTHNOW',      # "Current Asthma" - Do you still have asthma?
    
    # Asthma-specific questions (only asked if respondent has asthma)
    'ASATTACK',     # Asthma attack in past 12 months
    'ASERVIST',     # Emergency room visits for asthma
    'ASDRVIST',     # Urgent care visits for asthma  
    'ASYMPTOM',     # Frequency of asthma symptoms
    'ASNOSLE',      # Sleep problems due to asthma
    'ASNOSLEP',     # Alternative coding for sleep problems
    'ASTHMED3',     # Currently taking asthma medication
    'ASINHALR',     # Inhaler use for asthma
    'ASTHMAAGE',    # Age when first told had asthma
    'ASTHMAGE',     # Alternative coding for asthma age
    'ASRCHKUP',     # Routine checkup for asthma
    'ASACTLIM',     # Activity limitation due to asthma
    
    # Child asthma variables (if predicting adult asthma)
    'CASTHDX2',     # Child ever told they had asthma
    'CASTHNO2',     # Child still have asthma
]

# Maximum allowed effect size thresholds (features above these are suspicious)
MAX_CRAMERS_V = 0.5      # For categorical features
MAX_COHENS_D = 1.0       # For continuous features


class DataPreprocessor:
    def __init__(self, csv_path="test.csv", meta_path="Meta Data.xlsx"):
        self.csv_path = csv_path
        self.meta_path = meta_path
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
        self.leaked_features_removed = []  # Track what we removed
        self.suspicious_features_flagged = []  # Track high-correlation features
        
    def load_main_csv(self):
        print(f"[INFO] Loading main dataset from {self.csv_path}...")
        self.df = pd.read_csv(self.csv_path, encoding='latin1')
        print("[INFO] Shape:", self.df.shape)
        print("[INFO] First 5 columns:", self.df.columns.tolist()[:5])
        return self.df
    
    def read_all_metadata(self):
        if not os.path.exists(self.meta_path):
            print(f"[WARN] {self.meta_path} not found; will use CSV heuristics only.")
            return pd.DataFrame()
        
        print(f"[INFO] Reading metadata from {self.meta_path}...")
        xl = pd.ExcelFile(self.meta_path)
        frames = []
        for sheet in xl.sheet_names:
            try:
                tmp = xl.parse(sheet)
                tmp["sheet"] = sheet
                frames.append(tmp)
            except Exception as e:
                print(f"[WARN] Failed to parse sheet {sheet}: {e}")
        if not frames:
            print("[WARN] No metadata frames loaded; returning empty DataFrame.")
            return pd.DataFrame()
        meta_all = pd.concat(frames, ignore_index=True)
        print("[INFO] Metadata combined shape:", meta_all.shape)
        return meta_all
    
    def auto_detect_target_from_meta(self, meta_df, data_df):
        data_cols = list(data_df.columns)
        data_cols_lower_map = {c.lower(): c for c in data_cols}
        
        if meta_df is None or meta_df.empty:
            print("[WARN] Metadata empty; using CSV heuristics for target.")
            return self.auto_detect_target_from_csv(data_df)
        
        meta_text = meta_df.astype(str)
        candidate_rows = meta_text.apply(
            lambda row: any("asthma" in str(x).lower() for x in row),
            axis=1
        )
        asthma_meta = meta_df.loc[candidate_rows].copy()
        print(f"[INFO] Rows mentioning 'asthma' in metadata: {asthma_meta.shape[0]}")
        
        candidates = []
        for idx, row in asthma_meta.iterrows():
            for val in row.values:
                val_str = str(val).strip()
                if val_str in data_cols:
                    candidates.append(val_str)
                if val_str.lower() in data_cols_lower_map:
                    candidates.append(data_cols_lower_map[val_str.lower()])
        
        candidates = list(dict.fromkeys(candidates))
        print("[INFO] Metadata candidate target columns (direct match):", candidates)
        
        refined_candidates = []
        for idx, row in asthma_meta.iterrows():
            row_text = " ".join(map(str, row.values)).lower()
            if "current" in row_text or "still" in row_text or "status" in row_text:
                for val in row.values:
                    val_str = str(val).strip()
                    if val_str in data_cols:
                        refined_candidates.append(val_str)
                    if val_str.lower() in data_cols_lower_map:
                        refined_candidates.append(data_cols_lower_map[val_str.lower()])
        
        refined_candidates = list(dict.fromkeys(refined_candidates))
        
        if refined_candidates:
            print("[INFO] Refined metadata candidates (current/still/status):", refined_candidates)
            target = refined_candidates[0]
            print(f"[INFO] Auto-detected TARGET (from refined metadata): {target}")
            return target
        
        if candidates:
            target = candidates[0]
            print(f"[INFO] Auto-detected TARGET (from basic metadata): {target}")
            return target
        
        print("[WARN] No clear target from metadata; using CSV heuristics.")
        return self.auto_detect_target_from_csv(data_df)
    
    def auto_detect_target_from_csv(self, df):
        cols = list(df.columns)
        asthma_cols = [c for c in cols if "asthma" in c.lower()]
        
        if asthma_cols:
            print("[INFO] CSV heuristic: columns with 'asthma':", asthma_cols)
            return asthma_cols[0]
        
        for key in ["target", "label", "class", "outcome", "status"]:
            candidates = [c for c in cols if key in c.lower()]
            if candidates:
                print(f"[INFO] CSV heuristic: columns containing '{key}':", candidates)
                return candidates[0]
        
        print("[WARN] Could not detect asthma column; using last column:", cols[-1])
        return cols[-1]
    
    def remove_leaked_features(self):
        """
        CRITICAL: Remove features that directly encode the target variable.
        This must be called BEFORE any other processing.
        """
        print("\n" + "="*70)
        print("🛡️  LEAKAGE PREVENTION: Checking for leaked features...")
        print("="*70)
        
        # Find leaked features present in the dataset
        leaked_in_data = [col for col in LEAKED_FEATURES if col in self.df.columns]
        
        # Also check for any column containing 'asth' that isn't the target
        additional_suspicious = []
        for col in self.df.columns:
            if col == self.target_col:
                continue
            col_lower = col.lower()
            # Check for asthma-related naming patterns
            if any(pattern in col_lower for pattern in ['asth', 'ltasth', 'casthm', 'asthms']):
                if col not in leaked_in_data:
                    additional_suspicious.append(col)
        
        # Combine and deduplicate
        all_leaked = list(set(leaked_in_data + additional_suspicious))
        
        if all_leaked:
            print(f"\n[CRITICAL] Found {len(all_leaked)} leaked/suspicious features to remove:")
            for col in all_leaked:
                print(f"  ❌ {col}")
            
            self.df = self.df.drop(columns=all_leaked, errors='ignore')
            self.leaked_features_removed = all_leaked
            
            print(f"\n[INFO] ✅ Removed {len(all_leaked)} leaked features")
            print(f"[INFO] New shape: {self.df.shape}")
        else:
            print("[INFO] ✅ No known leaked features found in dataset")
        
        return self.df
    
    def basic_cleaning(self):
        """Basic data cleaning - now called AFTER leakage removal"""
        print("\n[INFO] Starting basic cleaning...")
        self.df = self.df.copy()
        
        # Drop empty columns
        empty_cols = [c for c in self.df.columns if self.df[c].isna().all()]
        if empty_cols:
            print("[INFO] Dropping empty columns:", len(empty_cols))
            self.df = self.df.drop(columns=empty_cols)
        
        # Drop rows with missing target
        self.df = self.df.dropna(subset=[self.target_col])
        print("[INFO] After dropping missing target rows, shape:", self.df.shape)
        
        # Replace infinities with NaN
        self.df = self.df.replace([np.inf, -np.inf], np.nan)
        
        # Drop constant columns
        constant_cols = [c for c in self.df.columns 
                        if self.df[c].nunique(dropna=True) <= 1 and c != self.target_col]
        if constant_cols:
            print("[INFO] Dropping constant columns:", len(constant_cols))
            self.df = self.df.drop(columns=constant_cols)
        
        return self.df
    
    def split_numeric_categorical(self):
        feature_cols = [c for c in self.df.columns if c != self.target_col]
        
        for col in feature_cols:
            if pd.api.types.is_numeric_dtype(self.df[col]):
                if self.df[col].nunique(dropna=True) > 15:
                    self.num_cols.append(col)
                else:
                    self.cat_cols.append(col)
            else:
                self.cat_cols.append(col)
        
        print("[INFO] Categorical columns:", len(self.cat_cols))
        print("[INFO] Continuous columns:", len(self.num_cols))
        return self.cat_cols, self.num_cols
    
    def cramers_v(self, confusion_matrix):
        chi2 = chi2_contingency(confusion_matrix)[0]
        n = confusion_matrix.sum().sum()
        r, k = confusion_matrix.shape
        return np.sqrt(chi2 / (n * (min(r - 1, k - 1) + 1e-9)))
    
    def feature_validation(self):
        """
        Feature validation with LEAKAGE DETECTION.
        Features with suspiciously high correlations are flagged and excluded.
        """
        print("\n[INFO] Starting feature validation with leakage detection...")
        rows = []
        train_data = pd.concat([self.X_train, self.y_train], axis=1)
        y = train_data[self.target_col].values
        
        # Process categorical features
        for col in self.cat_cols:
            ct = pd.crosstab(train_data[col], train_data[self.target_col])
            if ct.shape[0] < 2 or ct.shape[1] < 2:
                p_val = 1.0
                effect = 0.0
            else:
                chi2, p_val, dof, expected = chi2_contingency(ct)
                effect = self.cramers_v(ct)
            
            # Flag suspiciously high correlations (potential leakage)
            is_suspicious = effect > MAX_CRAMERS_V
            if is_suspicious:
                print(f"  ⚠️  SUSPICIOUS: {col} has Cramér's V = {effect:.4f} (threshold: {MAX_CRAMERS_V})")
                self.suspicious_features_flagged.append((col, 'categorical', effect))
            
            rows.append({
                "feature": col,
                "type": "categorical",
                "p_value": p_val,
                "effect_size": effect,
                "criterion": "Chi-square + Cramér's V",
                "suspicious_leakage": is_suspicious,
            })
        
        # Process continuous features
        for col in self.num_cols:
            x = train_data[col].values
            mask_valid = ~np.isnan(x)
            x_valid = x[mask_valid]
            y_valid = train_data[self.target_col].values[mask_valid]
            
            group1 = x_valid[y_valid == 1]
            group0 = x_valid[y_valid == 0]
            
            if len(group1) < 2 or len(group0) < 2:
                p_val = 1.0
                d = 0.0
            else:
                f_stat, p_val = f_oneway(group1, group0)
                m1, m0 = group1.mean(), group0.mean()
                s1, s0 = group1.std(), group0.std()
                sp = np.sqrt(((len(group1)-1)*s1**2 + (len(group0)-1)*s0**2) / max(len(group1)+len(group0)-2, 1))
                d = np.abs((m1 - m0) / (sp + 1e-9))
            
            # Flag suspiciously high effect sizes (potential leakage)
            is_suspicious = d > MAX_COHENS_D
            if is_suspicious:
                print(f"  ⚠️  SUSPICIOUS: {col} has Cohen's d = {d:.4f} (threshold: {MAX_COHENS_D})")
                self.suspicious_features_flagged.append((col, 'continuous', d))
            
            rows.append({
                "feature": col,
                "type": "continuous",
                "p_value": p_val,
                "effect_size": d,
                "criterion": "ANOVA + Cohen's d",
                "suspicious_leakage": is_suspicious,
            })
        
        self.fv_df = pd.DataFrame(rows)
        
        # Apply keep criteria WITH leakage exclusion
        keep_mask = []
        for idx, row in self.fv_df.iterrows():
            # NEVER keep suspicious features (potential leakage)
            if row.get("suspicious_leakage", False):
                keep = False
            elif row["type"] == "categorical":
                keep = (row["p_value"] < 0.05) and (row["effect_size"] >= 0.10)
            else:
                keep = (row["p_value"] < 0.05) and (row["effect_size"] >= 0.20)
            keep_mask.append(keep)
        
        self.fv_df["keep"] = keep_mask
        
        # Summary
        n_kept = self.fv_df["keep"].sum()
        n_total = self.fv_df.shape[0]
        n_suspicious = len(self.suspicious_features_flagged)
        
        print(f"\n[INFO] Feature validation complete:")
        print(f"  - Total features evaluated: {n_total}")
        print(f"  - Features kept: {n_kept}")
        print(f"  - Suspicious features excluded: {n_suspicious}")
        
        if n_suspicious > 0:
            print(f"\n[WARN] {n_suspicious} features excluded due to suspiciously high correlation!")
            print("       These may indicate data leakage.")
        
        return self.fv_df
    
    def check_class_imbalance(self):
        """Check and report class imbalance in the target variable"""
        print("\n[INFO] Checking class distribution...")
        
        value_counts = self.df[self.target_col].value_counts()
        total = len(self.df)
        
        print(f"\n  Class Distribution:")
        for cls, count in value_counts.items():
            pct = (count / total) * 100
            print(f"    Class {cls}: {count:,} samples ({pct:.1f}%)")
        
        # Check for severe imbalance (minority class < 10%)
        minority_pct = (value_counts.min() / total) * 100
        
        if minority_pct < 5:
            print(f"\n  ⚠️  SEVERE CLASS IMBALANCE DETECTED!")
            print(f"      Minority class is only {minority_pct:.1f}% of data")
            print(f"      Consider using: SMOTE, class weights, or undersampling")
        elif minority_pct < 20:
            print(f"\n  ⚠️  Moderate class imbalance detected ({minority_pct:.1f}%)")
            print(f"      Consider using class weights in your models")
        else:
            print(f"\n  ✅ Class distribution is reasonably balanced")
        
        return minority_pct
    
    def build_preprocessor(self):
        kept_features = self.fv_df[self.fv_df["keep"]]["feature"].tolist()
        self.cat_keep = [c for c in self.cat_cols if c in kept_features]
        self.num_keep = [c for c in self.num_cols if c in kept_features]
        
        print(f"\n[INFO] Building preprocessor with:")
        print(f"  - Categorical features: {len(self.cat_keep)}")
        print(f"  - Continuous features: {len(self.num_keep)}")
        
        numeric_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ])
        
        self.preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, self.num_keep),
                ("cat", categorical_transformer, self.cat_keep),
            ]
        )
        
        return self.preprocessor
    
    def verify_no_leakage(self):
        """Final verification that no obvious leaked features remain"""
        print("\n[INFO] Final leakage verification...")
        
        all_kept = self.cat_keep + self.num_keep
        suspicious = []
        
        for col in all_kept:
            col_lower = col.lower()
            if any(pattern in col_lower for pattern in ['asth', 'ltasth', 'casthm']):
                suspicious.append(col)
        
        if suspicious:
            print(f"  ❌ POTENTIAL LEAKED FEATURES STILL PRESENT: {suspicious}")
            print(f"     Please review these features manually!")
            return False
        else:
            print(f"  ✅ No obvious asthma-related features in final feature set")
            return True
    
    def preprocess_all(self):
        """Main preprocessing pipeline with leakage prevention"""
        print("\n" + "="*70)
        print("PREPROCESSING MODULE (WITH LEAKAGE PREVENTION)")
        print("="*70)
        
        # Load data
        self.load_main_csv()
        meta_df = self.read_all_metadata()
        
        # Detect target
        self.target_col = self.auto_detect_target_from_meta(meta_df, self.df)
        print(f"[INFO] FINAL selected target column: {self.target_col}")
        
        # =====================================================
        # CRITICAL: Remove leaked features FIRST
        # =====================================================
        self.remove_leaked_features()
        
        # Clean data
        self.basic_cleaning()
        
        # Check class imbalance
        self.check_class_imbalance()
        
        # Process target variable - BRFSS specific handling
        print("\n[INFO] Processing target variable...")
        
        # Get unique values
        unique_vals = self.df[self.target_col].dropna().unique()
        print(f"[INFO] Unique target values: {sorted(unique_vals)}")
        
        # BRFSS coding: 1=Yes, 2=No, 7=Don't know/Not sure, 9=Refused
        # We need to: keep only 1 and 2, map 1->1 (positive), 2->0 (negative)
        if set(unique_vals).issubset({1, 2, 7, 9}):
            print("[INFO] Detected BRFSS coding (1=Yes, 2=No, 7=DK, 9=Refused)")
            
            # Count what we're dropping
            n_dk = (self.df[self.target_col] == 7).sum()
            n_ref = (self.df[self.target_col] == 9).sum()
            if n_dk > 0 or n_ref > 0:
                print(f"[INFO] Dropping {n_dk} 'Don't know' and {n_ref} 'Refused' responses")
            
            # Keep only valid responses (1=Yes, 2=No)
            self.df = self.df[self.df[self.target_col].isin([1, 2])]
            
            # Map: 1 (Yes/has condition) -> 1, 2 (No) -> 0
            self.df[self.target_col] = (self.df[self.target_col] == 1).astype(int)
            
        elif self.df[self.target_col].dtype == object:
            # String labels
            unique_vals = self.df[self.target_col].dropna().unique()
            if len(unique_vals) == 2:
                mapping = {unique_vals[0]: 0, unique_vals[1]: 1}
                self.df[self.target_col] = self.df[self.target_col].map(mapping)
            else:
                # Try to find yes/no patterns
                yes_vals = [v for v in unique_vals if 'yes' in str(v).lower()]
                no_vals = [v for v in unique_vals if 'no' in str(v).lower()]
                if yes_vals and no_vals:
                    self.df = self.df[self.df[self.target_col].isin(yes_vals + no_vals)]
                    self.df[self.target_col] = self.df[self.target_col].isin(yes_vals).astype(int)
                else:
                    raise ValueError(f"Cannot parse target values: {unique_vals}")
                    
        elif len(unique_vals) == 2:
            # Already binary, ensure 0/1 encoding
            if set(unique_vals) == {1, 2}:
                self.df[self.target_col] = (self.df[self.target_col] == 1).astype(int)
            elif set(unique_vals) == {0, 1}:
                self.df[self.target_col] = self.df[self.target_col].astype(int)
            else:
                mapping = {min(unique_vals): 0, max(unique_vals): 1}
                self.df[self.target_col] = self.df[self.target_col].map(mapping)
        else:
            # Continuous target - binarize by median
            print(f"[WARN] Target has {len(unique_vals)} unique values, binarizing by median")
            median = self.df[self.target_col].median()
            self.df[self.target_col] = (self.df[self.target_col] > median).astype(int)
        
        print("\n[INFO] Target value distribution:")
        print(self.df[self.target_col].value_counts())
        
        # Split features
        self.split_numeric_categorical()

        # Initial split for feature validation
        X = self.df.drop(columns=[self.target_col])
        y = self.df[self.target_col].astype(int)

        X_train_full, self.X_test, y_train_full, self.y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_train_full, y_train_full, test_size=0.2, stratify=y_train_full, random_state=42
        )

        print(f"\n✅ Initial data splits complete!")
        print(f"Train: {self.X_train.shape}, Val: {self.X_val.shape}, Test: {self.X_test.shape}")

        # Feature validation (with leakage detection)
        self.feature_validation()

        # Select only the validated features (keep target column)
        print("\n[INFO] Selecting validated features...")

        selected_columns = self.fv_df[self.fv_df["keep"]]["feature"].tolist()
        selected_columns.append(self.target_col)

        self.df = self.df[selected_columns]
        
        before_rows = self.df.shape[0]
        
        # Only drop rows where TARGET is missing (features will be imputed later)
        self.df = self.df.dropna(subset=[self.target_col])
        
        # Drop exact duplicate rows
        self.df = self.df.drop_duplicates()
        
        after_rows = self.df.shape[0]

        print(f"[INFO] Selected {len(selected_columns)-1} features + target")
        print(f"[INFO] Rows before cleaning: {before_rows}")
        print(f"[INFO] Rows after removing target NULLs and duplicates: {after_rows}")
        
        # Safety check: ensure we have enough data
        if after_rows < 100:
            raise ValueError(f"Too few rows remaining after cleaning ({after_rows}). "
                           "Check your data and feature selection criteria.")
        
        # Report missing value status (will be imputed by preprocessor)
        missing_pct = (self.df.isnull().sum().sum() / (self.df.shape[0] * self.df.shape[1])) * 100
        print(f"[INFO] Remaining missing values: {missing_pct:.2f}% (will be imputed)")

        # Re-create splits on CLEANED dataset
        X = self.df.drop(columns=[self.target_col])
        y = self.df[self.target_col].astype(int)

        X_train_full, self.X_test, y_train_full, self.y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_train_full, y_train_full, test_size=0.2, stratify=y_train_full, random_state=42
        )

        print(f"\n✅ Data splits re-created after row cleaning!")
        print(f"Train: {self.X_train.shape}, Val: {self.X_val.shape}, Test: {self.X_test.shape}")

        # Build preprocessor
        self.build_preprocessor()
        
        # Final leakage verification
        self.verify_no_leakage()
        
        # Transform data
        self.X_train_transformed = self.preprocessor.fit_transform(self.X_train)
        self.X_val_transformed = self.preprocessor.transform(self.X_val)
        self.X_test_transformed = self.preprocessor.transform(self.X_test)
        
        print(f"\n[INFO] Transformed feature space: {self.X_train_transformed.shape}")
        
        # Final summary
        print("\n" + "="*70)
        print("✅ PREPROCESSING COMPLETE!")
        print("="*70)
        print(f"  Leaked features removed: {len(self.leaked_features_removed)}")
        print(f"  Suspicious features excluded: {len(self.suspicious_features_flagged)}")
        print(f"  Final feature count: {self.X_train_transformed.shape[1]}")
        print("="*70)
        
        return self
    
    def save_preprocessed_data(self, output_dir="preprocessed_data"):
        """Save all preprocessed data for algorithm modules"""
        os.makedirs(output_dir, exist_ok=True)
        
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
            # NEW: Track leakage prevention actions
            'leaked_features_removed': self.leaked_features_removed,
            'suspicious_features_flagged': self.suspicious_features_flagged,
        }
        
        with open(f"{output_dir}/preprocessed_data.pkl", 'wb') as f:
            pickle.dump(data_package, f)
        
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
# STANDALONE EXECUTION FOR TESTING
# =============================================================================
if __name__ == "__main__":
    print("\n" + "="*70)
    print("RUNNING PREPROCESSING MODULE STANDALONE")
    print("="*70)
    
    # Initialize and run
    preprocessor = DataPreprocessor()
    preprocessor.preprocess_all()
    preprocessor.save_preprocessed_data()
    
    print("\n[INFO] Preprocessing complete! Run algorithm modules next.")