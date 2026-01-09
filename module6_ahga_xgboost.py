"""
Module 6: AHGA-XGBoost (Advanced Hybrid Genetic Algorithm)
G-Mean Optimized XGBoost for Imbalanced Asthma Prediction
BRFSS 2024 Version
"""
import os
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import time
import pickle
import random
import copy
import math
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, roc_auc_score, recall_score, 
                            precision_score, f1_score, confusion_matrix)
from sklearn.base import BaseEstimator, ClassifierMixin
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

np.random.seed(42)
random.seed(42)

# =============================================================================
# CHAOTIC MAPS FOR ISLAND MODEL
# =============================================================================

class LogisticMap:
    """Logistic chaotic map: z_{t+1} = r * z_t * (1 - z_t)"""
    def __init__(self, r=4.0, z0=None):
        self.r = r
        self.z = z0 if z0 else np.random.rand()
    
    def next(self):
        self.z = self.r * self.z * (1 - self.z)
        return self.z

class TentMap:
    """Tent chaotic map"""
    def __init__(self, z0=None):
        self.z = z0 if z0 else np.random.rand()
    
    def next(self):
        if self.z < 0.5:
            self.z = 2 * self.z
        else:
            self.z = 2 * (1 - self.z)
        return self.z

class SineMap:
    """Sine chaotic map: z_{t+1} = sin(pi * z_t)"""
    def __init__(self, z0=None):
        self.z = z0 if z0 else np.random.rand()
    
    def next(self):
        self.z = np.sin(np.pi * self.z)
        return self.z

# =============================================================================
# CHROMOSOME ENCODING
# =============================================================================

class AHGAChromosome:
    """
    Chromosome encoding for AHGA-XGBoost
    Encodes: Feature mask + XGBoost hyperparameters + Classification threshold
    """
    def __init__(self, n_features, chaotic_map=None, bounds=None):
        self.n_features = n_features
        self.fitness = -float('inf')
        self.gmean = 0.0
        self.auc = 0.0
        self.sensitivity = 0.0
        self.specificity = 0.0
        
        self.bounds = bounds if bounds else {
            'n_estimators': (100, 500),
            'learning_rate': (0.01, 0.3),
            'max_depth': (3, 10),
            'subsample': (0.5, 1.0),
            'colsample_bytree': (0.5, 1.0),
            'gamma': (0.0, 2.0),
            'min_child_weight': (1, 10),
            'reg_alpha': (0.0, 1.0),
            'reg_lambda': (0.5, 2.0),
            'threshold': (0.2, 0.8),  # Classification threshold
        }
        
        # Initialize using chaotic map or random
        if chaotic_map:
            self.features = np.array([1 if chaotic_map.next() > 0.5 else 0 
                                     for _ in range(n_features)])
        else:
            self.features = np.random.randint(0, 2, n_features)
        
        # Ensure at least 10% features selected
        min_features = max(5, int(0.1 * n_features))
        if np.sum(self.features) < min_features:
            indices = np.random.choice(n_features, min_features, replace=False)
            self.features[indices] = 1
        
        # Initialize parameters
        self.params = {}
        for key, (low, high) in self.bounds.items():
            if chaotic_map:
                val = low + (high - low) * chaotic_map.next()
            else:
                val = np.random.uniform(low, high)
            
            if key in ['n_estimators', 'max_depth', 'min_child_weight']:
                self.params[key] = int(val)
            else:
                self.params[key] = val
    
    def get_xgb_params(self):
        """Get XGBoost parameters from chromosome"""
        p = {
            'n_estimators': int(self.params['n_estimators']),
            'learning_rate': self.params['learning_rate'],
            'max_depth': int(self.params['max_depth']),
            'subsample': self.params['subsample'],
            'colsample_bytree': self.params['colsample_bytree'],
            'gamma': self.params['gamma'],
            'min_child_weight': int(self.params['min_child_weight']),
            'reg_alpha': self.params['reg_alpha'],
            'reg_lambda': self.params['reg_lambda'],
            'n_jobs': 1,  # Avoid Windows serialization issues with joblib/loky
            'objective': 'binary:logistic',
            'verbosity': 0,
            'eval_metric': 'auc',
            'use_label_encoder': False,
            'random_state': 42,
        }
        return p
    
    def get_threshold(self):
        """Get classification threshold"""
        return self.params['threshold']

# =============================================================================
# ISLAND MODEL GENETIC ALGORITHM
# =============================================================================

class Island:
    """Single island in the island model GA"""
    def __init__(self, island_id, n_individuals, n_features, chaotic_map_type='logistic'):
        self.island_id = island_id
        self.n_individuals = n_individuals
        self.n_features = n_features
        
        # Initialize chaotic map based on type
        if chaotic_map_type == 'logistic':
            self.chaotic_map = LogisticMap()
        elif chaotic_map_type == 'tent':
            self.chaotic_map = TentMap()
        else:
            self.chaotic_map = SineMap()
        
        # Initialize population
        self.population = [
            AHGAChromosome(n_features, self.chaotic_map) 
            for _ in range(n_individuals)
        ]
        
        self.best_individual = None
    
    def get_best(self):
        """Get best individual from island"""
        return max(self.population, key=lambda x: x.fitness)
    
    def get_top_k(self, k):
        """Get top k individuals"""
        sorted_pop = sorted(self.population, key=lambda x: x.fitness, reverse=True)
        return sorted_pop[:k]

# =============================================================================
# G-MEAN FITNESS EVALUATOR
# =============================================================================

class GmeanFitnessEvaluator:
    """
    Evaluates chromosomes using G-Mean based fitness function
    F(θ) = α·G-Mean + β·AUC + γ·Sensitivity
    """
    def __init__(self, X, y, cv_folds=5, alpha=0.5, beta=0.3, gamma=0.2, 
                 use_smote=True, class_weight_ratio=None):
        self.X = X
        self.y = y
        self.cv_folds = cv_folds
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.use_smote = use_smote
        
        # Calculate class weight if not provided
        if class_weight_ratio is None:
            neg_count = (y == 0).sum()
            pos_count = (y == 1).sum()
            self.class_weight = neg_count / pos_count
        else:
            self.class_weight = class_weight_ratio
    
    def evaluate(self, chromosome):
        """Evaluate chromosome fitness"""
        selected_indices = np.where(chromosome.features == 1)[0]
        
        if len(selected_indices) < 3:
            return -1.0, 0.0, 0.0, 0.0, 0.0
        
        X_subset = self.X[:, selected_indices]
        threshold = chromosome.get_threshold()
        
        skf = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=42)
        
        gmean_scores = []
        auc_scores = []
        sens_scores = []
        spec_scores = []
        
        try:
            for train_idx, val_idx in skf.split(X_subset, self.y):
                X_tr, X_vl = X_subset[train_idx], X_subset[val_idx]
                y_tr, y_vl = self.y[train_idx], self.y[val_idx]
                
                # Apply SMOTE to training fold
                if self.use_smote:
                    try:
                        smote = SMOTE(random_state=42, k_neighbors=min(5, (y_tr == 1).sum() - 1))
                        X_tr, y_tr = smote.fit_resample(X_tr, y_tr)
                    except:
                        pass  # Skip SMOTE if fails
                
                # Train XGBoost with class weights
                params = chromosome.get_xgb_params()
                params['scale_pos_weight'] = self.class_weight
                
                model = XGBClassifier(**params)
                model.fit(X_tr, y_tr, verbose=False)
                
                # Predict with custom threshold
                y_proba = model.predict_proba(X_vl)[:, 1]
                y_pred = (y_proba >= threshold).astype(int)
                
                # Calculate metrics
                cm = confusion_matrix(y_vl, y_pred, labels=[0, 1])
                tn, fp, fn, tp = cm.ravel()
                
                sensitivity = tp / (tp + fn + 1e-9)
                specificity = tn / (tn + fp + 1e-9)
                gmean = np.sqrt(sensitivity * specificity)
                
                try:
                    auc = roc_auc_score(y_vl, y_proba)
                except:
                    auc = 0.5
                
                gmean_scores.append(gmean)
                auc_scores.append(auc)
                sens_scores.append(sensitivity)
                spec_scores.append(specificity)
            
            # Calculate mean metrics
            mean_gmean = np.mean(gmean_scores)
            mean_auc = np.mean(auc_scores)
            mean_sens = np.mean(sens_scores)
            mean_spec = np.mean(spec_scores)
            
            # Feature penalty (slight preference for fewer features)
            feature_penalty = 0.005 * (len(selected_indices) / chromosome.n_features)
            
            # G-Mean based fitness function
            fitness = (self.alpha * mean_gmean + 
                      self.beta * mean_auc + 
                      self.gamma * mean_sens - 
                      feature_penalty)
            
            return fitness, mean_gmean, mean_auc, mean_sens, mean_spec
            
        except Exception as e:
            return -1.0, 0.0, 0.0, 0.0, 0.0

# =============================================================================
# AHGA-XGBOOST OPTIMIZER
# =============================================================================

class AHGAXGBoostOptimizer(BaseEstimator, ClassifierMixin):
    """
    Advanced Hybrid Genetic Algorithm with G-Mean Optimization
    for Imbalanced Asthma Prediction
    """
    def __init__(self, 
                 n_islands=3,
                 n_individuals_per_island=10,
                 n_generations=15,
                 crossover_rate=0.8,
                 mutation_rate_init=0.1,
                 mutation_rate_final=0.01,
                 migration_threshold=0.7,
                 migration_rate=0.1,
                 use_smote=True,
                 cv_folds=5,
                 fitness_alpha=0.5,
                 fitness_beta=0.3,
                 fitness_gamma=0.2):
        
        self.n_islands = n_islands
        self.n_individuals_per_island = n_individuals_per_island
        self.n_generations = n_generations
        self.crossover_rate = crossover_rate
        self.mutation_rate_init = mutation_rate_init
        self.mutation_rate_final = mutation_rate_final
        self.migration_threshold = migration_threshold
        self.migration_rate = migration_rate
        self.use_smote = use_smote
        self.cv_folds = cv_folds
        self.fitness_alpha = fitness_alpha
        self.fitness_beta = fitness_beta
        self.fitness_gamma = fitness_gamma
        
        # Chaotic map types for each island
        self.map_types = ['logistic', 'tent', 'sine']
        
        self.islands = []
        self.best_individual = None
        self.global_best_fitness = -float('inf')
        self.history = []
        self.final_model = None
        self.selected_features_idx = None
        self.optimal_threshold = 0.5
        self.feature_names = None
    
    def fit(self, X, y, feature_names=None):
        """Train AHGA-XGBoost"""
        if hasattr(X, 'toarray'):
            X = X.toarray()
        if isinstance(X, pd.DataFrame):
            X = X.values
        if isinstance(y, pd.Series):
            y = y.values
        
        self.feature_names = feature_names
        n_features = X.shape[1]
        
        print("\n" + "="*70)
        print("AHGA-XGBoost: Advanced Hybrid Genetic Algorithm")
        print("="*70)
        print(f"Islands: {self.n_islands}")
        print(f"Individuals per island: {self.n_individuals_per_island}")
        print(f"Generations: {self.n_generations}")
        print(f"Features: {n_features}")
        print(f"Samples: {len(y)} (Pos: {(y==1).sum()}, Neg: {(y==0).sum()})")
        print(f"Fitness weights: α={self.fitness_alpha}, β={self.fitness_beta}, γ={self.fitness_gamma}")
        print("="*70)
        
        # Initialize fitness evaluator
        evaluator = GmeanFitnessEvaluator(
            X, y, 
            cv_folds=self.cv_folds,
            alpha=self.fitness_alpha,
            beta=self.fitness_beta,
            gamma=self.fitness_gamma,
            use_smote=self.use_smote
        )
        
        # Initialize islands with different chaotic maps
        print("\n[AHGA] Initializing islands with heterogeneous chaotic maps...")
        self.islands = []
        for i in range(self.n_islands):
            map_type = self.map_types[i % len(self.map_types)]
            island = Island(i, self.n_individuals_per_island, n_features, map_type)
            self.islands.append(island)
            print(f"  Island {i}: {map_type.capitalize()} Map")
        
        # Evaluate initial populations
        print("\n[AHGA] Evaluating initial populations...")
        for island in self.islands:
            for ind in island.population:
                fitness, gmean, auc, sens, spec = evaluator.evaluate(ind)
                ind.fitness = fitness
                ind.gmean = gmean
                ind.auc = auc
                ind.sensitivity = sens
                ind.specificity = spec
                
                if fitness > self.global_best_fitness:
                    self.global_best_fitness = fitness
                    self.best_individual = copy.deepcopy(ind)
        
        print(f"[AHGA] Initial best fitness: {self.global_best_fitness:.4f}")
        
        # Evolution loop
        for gen in range(self.n_generations):
            gen_start = time.time()
            
            # Adaptive mutation rate
            mutation_rate = self.mutation_rate_init - (
                (self.mutation_rate_init - self.mutation_rate_final) * gen / self.n_generations
            )
            
            # Evolve each island
            for island in self.islands:
                new_population = []
                
                # Elitism - keep best individual
                elite = island.get_best()
                new_population.append(copy.deepcopy(elite))
                
                # Generate offspring
                while len(new_population) < island.n_individuals:
                    # Tournament selection
                    parent1 = self._tournament_select(island.population)
                    parent2 = self._tournament_select(island.population)
                    
                    # Crossover
                    if random.random() < self.crossover_rate:
                        child1, child2 = self._crossover(parent1, parent2, island.chaotic_map)
                    else:
                        child1, child2 = copy.deepcopy(parent1), copy.deepcopy(parent2)
                    
                    # Mutation
                    self._mutate(child1, mutation_rate, island.chaotic_map)
                    self._mutate(child2, mutation_rate, island.chaotic_map)
                    
                    new_population.extend([child1, child2])
                
                island.population = new_population[:island.n_individuals]
                
                # Evaluate new population
                for ind in island.population:
                    fitness, gmean, auc, sens, spec = evaluator.evaluate(ind)
                    ind.fitness = fitness
                    ind.gmean = gmean
                    ind.auc = auc
                    ind.sensitivity = sens
                    ind.specificity = spec
                    
                    if fitness > self.global_best_fitness:
                        self.global_best_fitness = fitness
                        self.best_individual = copy.deepcopy(ind)
            
            # Chaotic migration between islands
            for island in self.islands:
                z = island.chaotic_map.next()
                if z > self.migration_threshold:
                    # Migrate top individuals to next island
                    n_migrate = max(1, int(self.migration_rate * island.n_individuals))
                    migrants = island.get_top_k(n_migrate)
                    
                    next_island_idx = (island.island_id + 1) % self.n_islands
                    next_island = self.islands[next_island_idx]
                    
                    # Replace worst individuals in next island
                    sorted_pop = sorted(next_island.population, key=lambda x: x.fitness)
                    for i, migrant in enumerate(migrants):
                        if i < len(sorted_pop):
                            sorted_pop[i] = copy.deepcopy(migrant)
                    
                    next_island.population = sorted_pop
            
            # Calculate generation statistics
            all_fitness = [ind.fitness for island in self.islands for ind in island.population]
            avg_fitness = np.mean(all_fitness)
            
            self.history.append({
                'generation': gen + 1,
                'best_fitness': self.global_best_fitness,
                'avg_fitness': avg_fitness,
                'best_gmean': self.best_individual.gmean,
                'best_sens': self.best_individual.sensitivity,
                'best_spec': self.best_individual.specificity,
                'best_threshold': self.best_individual.get_threshold()
            })
            
            gen_time = time.time() - gen_start
            print(f"[Gen {gen+1:2d}/{self.n_generations}] "
                  f"Best: {self.global_best_fitness:.4f} | "
                  f"G-Mean: {self.best_individual.gmean:.4f} | "
                  f"Sens: {self.best_individual.sensitivity:.4f} | "
                  f"Spec: {self.best_individual.specificity:.4f} | "
                  f"τ: {self.best_individual.get_threshold():.3f} | "
                  f"Time: {gen_time:.1f}s")
        
        # Train final model
        print("\n[AHGA] Training final model with best parameters...")
        features_mask = self.best_individual.features == 1
        X_subset = X[:, features_mask]
        self.selected_features_idx = np.where(features_mask)[0]
        
        # DO NOT apply SMOTE to final training - use class weights instead
        # SMOTE during final training causes threshold mismatch with test data
        
        # Train final XGBoost with class weights only
        params = self.best_individual.get_xgb_params()
        neg_count = (y == 0).sum()
        pos_count = (y == 1).sum()
        params['scale_pos_weight'] = neg_count / pos_count
        
        self.final_model = XGBClassifier(**params)
        self.final_model.fit(X_subset, y, verbose=False)
        
        # Store the GA-optimized threshold as initial value
        # Will be re-optimized on validation set during fit_with_validation
        self.optimal_threshold = self.best_individual.get_threshold()
        
        print(f"\n[AHGA] ✅ Optimization Complete!")
        print(f"[AHGA] Best Fitness: {self.global_best_fitness:.4f}")
        print(f"[AHGA] Best G-Mean (CV): {self.best_individual.gmean:.4f}")
        print(f"[AHGA] Selected Features: {sum(features_mask)}/{n_features}")
        print(f"[AHGA] GA Threshold: {self.optimal_threshold:.3f}")
        
        return self
    
    def optimize_threshold_on_validation(self, X_val, y_val):
        """
        Find optimal threshold on validation set using Youden's J statistic
        This prevents overfitting the threshold to training data
        """
        print("\n[AHGA] Optimizing threshold on validation set...")
        
        y_proba = self.predict_proba(X_val)[:, 1]
        
        best_threshold = 0.5
        best_gmean = 0.0
        best_j = 0.0
        
        # Search thresholds from 0.1 to 0.9
        for thresh in np.arange(0.1, 0.9, 0.01):
            y_pred = (y_proba >= thresh).astype(int)
            cm = confusion_matrix(y_val, y_pred, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()
            
            sens = tp / (tp + fn + 1e-9)
            spec = tn / (tn + fp + 1e-9)
            gmean = np.sqrt(sens * spec)
            j_stat = sens + spec - 1  # Youden's J
            
            if gmean > best_gmean:
                best_gmean = gmean
                best_threshold = thresh
                best_j = j_stat
        
        self.optimal_threshold = best_threshold
        print(f"[AHGA] Optimal threshold (validation): {best_threshold:.3f}")
        print(f"[AHGA] Expected G-Mean: {best_gmean:.4f}")
        print(f"[AHGA] Youden's J: {best_j:.4f}")
        
        return best_threshold
    
    def predict(self, X, threshold=None):
        """Predict using optimal threshold"""
        if threshold is None:
            threshold = self.optimal_threshold
        
        proba = self.predict_proba(X)[:, 1]
        return (proba >= threshold).astype(int)
    
    def predict_proba(self, X):
        """Predict probabilities"""
        if hasattr(X, 'toarray'):
            X = X.toarray()
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        X_subset = X[:, self.selected_features_idx]
        return self.final_model.predict_proba(X_subset)
    
    def _tournament_select(self, population, k=3):
        """Tournament selection"""
        indices = random.sample(range(len(population)), min(k, len(population)))
        candidates = [population[i] for i in indices]
        return max(candidates, key=lambda x: x.fitness)
    
    def _crossover(self, parent1, parent2, chaotic_map):
        """Two-point crossover with BLX-α for continuous parameters"""
        child1 = AHGAChromosome(parent1.n_features, chaotic_map, parent1.bounds)
        child2 = AHGAChromosome(parent1.n_features, chaotic_map, parent1.bounds)
        
        # Two-point crossover for features
        n = parent1.n_features
        pt1, pt2 = sorted(random.sample(range(n), 2))
        
        child1.features = np.concatenate([
            parent1.features[:pt1],
            parent2.features[pt1:pt2],
            parent1.features[pt2:]
        ])
        child2.features = np.concatenate([
            parent2.features[:pt1],
            parent1.features[pt1:pt2],
            parent2.features[pt2:]
        ])
        
        # BLX-α crossover for parameters
        alpha = chaotic_map.next()
        for key in parent1.params:
            v1, v2 = parent1.params[key], parent2.params[key]
            low, high = parent1.bounds[key]
            
            d = abs(v1 - v2)
            new_low = max(low, min(v1, v2) - alpha * d)
            new_high = min(high, max(v1, v2) + alpha * d)
            
            child1.params[key] = new_low + chaotic_map.next() * (new_high - new_low)
            child2.params[key] = new_low + chaotic_map.next() * (new_high - new_low)
            
            if key in ['n_estimators', 'max_depth', 'min_child_weight']:
                child1.params[key] = int(child1.params[key])
                child2.params[key] = int(child2.params[key])
        
        return child1, child2
    
    def _mutate(self, chromosome, mutation_rate, chaotic_map):
        """Adaptive mutation"""
        # Mutate features
        for i in range(chromosome.n_features):
            if chaotic_map.next() < mutation_rate:
                chromosome.features[i] = 1 - chromosome.features[i]
        
        # Ensure minimum features
        min_features = max(5, int(0.1 * chromosome.n_features))
        if np.sum(chromosome.features) < min_features:
            indices = np.random.choice(chromosome.n_features, min_features, replace=False)
            chromosome.features[indices] = 1
        
        # Mutate parameters
        for key, (low, high) in chromosome.bounds.items():
            if chaotic_map.next() < mutation_rate:
                perturbation = (chaotic_map.next() - 0.5) * 2 * 0.2 * (high - low)
                new_val = chromosome.params[key] + perturbation
                new_val = np.clip(new_val, low, high)
                
                if key in ['n_estimators', 'max_depth', 'min_child_weight']:
                    chromosome.params[key] = int(new_val)
                else:
                    chromosome.params[key] = new_val


# =============================================================================
# EVALUATION FUNCTIONS
# =============================================================================

def evaluate_model(y_true, y_proba, threshold=0.5):
    """Comprehensive model evaluation"""
    y_pred = (y_proba >= threshold).astype(int)
    
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    
    accuracy = accuracy_score(y_true, y_pred)
    sensitivity = tp / (tp + fn + 1e-9)
    specificity = tn / (tn + fp + 1e-9)
    ppv = tp / (tp + fp + 1e-9)
    npv = tn / (tn + fn + 1e-9)
    f1 = f1_score(y_true, y_pred)
    gmean = np.sqrt(sensitivity * specificity)
    
    try:
        auc = roc_auc_score(y_true, y_proba)
    except:
        auc = 0.5
    
    return {
        'accuracy': accuracy,
        'auc': auc,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'gmean': gmean,
        'ppv': ppv,
        'npv': npv,
        'f1': f1,
        'threshold': threshold,
        'tp': tp,
        'tn': tn,
        'fp': fp,
        'fn': fn
    }


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    print("\n" + "="*70)
    print("MODULE 6: AHGA-XGBoost (G-Mean Optimized)")
    print("="*70)
    
    # Load preprocessed data
    from preprocessing_module_brfss2024 import load_preprocessed_data
    
    try:
        data = load_preprocessed_data()
    except:
        from preprocessing_module import load_preprocessed_data
        data = load_preprocessed_data()
    
    X_train = data['X_train_transformed']
    X_val = data['X_val_transformed']  # Load validation set
    X_test = data['X_test_transformed']
    y_train = data['y_train']
    y_val = data['y_val']  # Load validation labels
    y_test = data['y_test']
    feature_names = data.get('feature_names', None)
    
    print(f"\n[INFO] Data loaded:")
    print(f"  Training samples: {len(y_train)}")
    print(f"  Validation samples: {len(y_val)}")
    print(f"  Test samples: {len(y_test)}")
    print(f"  Features: {X_train.shape[1]}")
    print(f"  Class balance (train): {(y_train==0).sum()}:{(y_train==1).sum()}")
    
    # Initialize AHGA-XGBoost
    ahga = AHGAXGBoostOptimizer(
        n_islands=3,
        n_individuals_per_island=10,
        n_generations=15,
        crossover_rate=0.8,
        mutation_rate_init=0.1,
        mutation_rate_final=0.01,
        migration_threshold=0.7,
        migration_rate=0.1,
        use_smote=True,  # SMOTE only during CV, not final training
        cv_folds=5,
        fitness_alpha=0.5,  # G-Mean weight
        fitness_beta=0.3,   # AUC weight
        fitness_gamma=0.2   # Sensitivity weight
    )
    
    # Train
    print("\n[INFO] Training AHGA-XGBoost...")
    start_time = time.time()
    ahga.fit(X_train, y_train, feature_names=feature_names)
    
    # CRITICAL: Optimize threshold on VALIDATION set (not training!)
    ahga.optimize_threshold_on_validation(X_val, y_val)
    
    training_time = time.time() - start_time
    
    # Evaluate on test set with validation-optimized threshold
    print("\n[INFO] Evaluating on test set with validation-optimized threshold...")
    y_proba_test = ahga.predict_proba(X_test)[:, 1]
    y_pred_test = ahga.predict(X_test)
    
    metrics = evaluate_model(y_test, y_proba_test, ahga.optimal_threshold)
    metrics['training_time'] = training_time
    
    # Print results
    print("\n" + "="*70)
    print("AHGA-XGBoost - TEST SET PERFORMANCE")
    print("="*70)
    print(f"{'Metric':<20} {'Value':<15}")
    print("-"*35)
    for key, val in metrics.items():
        if isinstance(val, float):
            print(f"{key:<20} {val:.4f}")
        else:
            print(f"{key:<20} {val}")
    print("="*70)
    
    # Save results
    os.makedirs("module_outputs", exist_ok=True)
    
    results = {
        'model_name': 'AHGA-XGBoost',
        'model': ahga,
        'metrics': metrics,
        'training_time': training_time,
        'y_proba': y_proba_test,
        'y_pred': y_pred_test,
        'history': ahga.history,
        'best_params': ahga.best_individual.get_xgb_params(),
        'optimal_threshold': ahga.optimal_threshold,
        'selected_features': ahga.selected_features_idx.tolist()
    }
    
    with open("module_outputs/module6_ahga_results.pkl", 'wb') as f:
        pickle.dump(results, f)
    
    # Save metrics CSV
    metrics_df = pd.DataFrame([metrics])
    metrics_df['Model'] = 'AHGA-XGBoost'
    metrics_df.to_csv("module_outputs/module6_ahga_metrics.csv", index=False)
    
    # Save evolution history
    history_df = pd.DataFrame(ahga.history)
    history_df.to_csv("module_outputs/module6_ahga_evolution_history.csv", index=False)
    
    print("\n[INFO] ✅ Module 6 Complete!")
    print("[INFO] Saved outputs:")
    print("  - module_outputs/module6_ahga_results.pkl")
    print("  - module_outputs/module6_ahga_metrics.csv")
    print("  - module_outputs/module6_ahga_evolution_history.csv")
    print("="*70)
    
    return results


if __name__ == "__main__":
    main()
