"""
Module 1: Chaotic Memetic Optimizer (CM-XGBoost) with Chaos
This module trains the main CM-XGBoost model and generates its outputs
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
from sklearn.metrics import accuracy_score, roc_auc_score, recall_score
from sklearn.base import BaseEstimator, ClassifierMixin
from xgboost import XGBClassifier

np.random.seed(42)
random.seed(42)

class ChaoticMap:
    def __init__(self, r=3.99, x0=None):
        self.r = r
        if x0 is None:
            self.x = np.random.rand()
        else:
            self.x = x0
    
    def next(self):
        self.x = self.r * self.x * (1 - self.x)
        return self.x
    
    def generate_sequence(self, length):
        return np.array([self.next() for _ in range(length)])

class HGA_Chromosome:
    def __init__(self, n_features, chaotic_map, bounds=None):
        self.n_features = n_features
        self.fitness = -float('inf')
        self.chaotic_map = chaotic_map
        self.bounds = bounds if bounds else {
            'n_estimators': (50, 500),
            'learning_rate': (0.01, 0.3),
            'max_depth': (3, 10),
            'subsample': (0.6, 1.0),
            'colsample_bytree': (0.6, 1.0),
            'gamma': (0.0, 3.0),
            'min_child_weight': (1, 7),
            'reg_alpha': (0.0, 5.0),
            'reg_lambda': (1.0, 5.0)
        }
        
        self.features = np.array([1 if chaotic_map.next() > 0.5 else 0 for _ in range(n_features)])
        if np.sum(self.features) == 0:
            idx = int(chaotic_map.next() * n_features)
            self.features[idx] = 1
        
        self.params = {}
        for key, (low, high) in self.bounds.items():
            val = low + (high - low) * chaotic_map.next()
            if isinstance(low, int):
                self.params[key] = int(val)
            else:
                self.params[key] = val
    
    def get_xgb_params(self):
        p = self.params.copy()
        p['n_jobs'] = -1
        p['objective'] = 'binary:logistic'
        p['verbosity'] = 0
        p['eval_metric'] = 'auc'
        p['n_estimators'] = int(p['n_estimators'])
        p['max_depth'] = int(p['max_depth'])
        p['min_child_weight'] = int(p['min_child_weight'])
        return p

class LocalSearch_Annealer:
    def __init__(self, X, y, cv_folds=3, initial_temp=1.0, cooling_rate=0.85, max_iter=10):
        self.X = X
        self.y = y
        self.cv_folds = cv_folds
        self.initial_temp = initial_temp
        self.cooling_rate = cooling_rate
        self.max_iter = max_iter
    
    def evaluate(self, chromosome):
        selected_indices = np.where(chromosome.features == 1)[0]
        if len(selected_indices) == 0:
            return -1.0
        
        X_subset = self.X[:, selected_indices]
        skf = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=42)
        model = XGBClassifier(**chromosome.get_xgb_params())
        
        try:
            auc_scores = []
            recall_scores = []
            for train_idx, val_idx in skf.split(X_subset, self.y):
                X_tr, X_vl = X_subset[train_idx], X_subset[val_idx]
                y_tr, y_vl = self.y[train_idx], self.y[val_idx]
                model.fit(X_tr, y_tr)
                y_proba = model.predict_proba(X_vl)[:, 1]
                y_pred = (y_proba >= 0.5).astype(int)
                auc_scores.append(roc_auc_score(y_vl, y_proba))
                recall_scores.append(recall_score(y_vl, y_pred))
            
            auc = np.mean(auc_scores)
            recall = np.mean(recall_scores)
            penalty = 0.01 * (len(selected_indices) / chromosome.n_features)
            fitness = 0.7 * auc + 0.3 * recall - penalty
            return fitness
        except Exception as e:
            return -1.0
    
    def optimize(self, chromosome):
        current_sol = copy.deepcopy(chromosome)
        if current_sol.fitness == -float('inf'):
            current_sol.fitness = self.evaluate(current_sol)
        
        current_fitness = current_sol.fitness
        best_local_sol = copy.deepcopy(current_sol)
        temp = self.initial_temp
        
        for i in range(self.max_iter):
            neighbor = copy.deepcopy(current_sol)
            param_key = random.choice(list(neighbor.bounds.keys()))
            low, high = neighbor.bounds[param_key]
            scale = (temp / self.initial_temp) * 0.2
            perturb = random.gauss(0, 1) * (high - low) * scale
            new_val = neighbor.params[param_key] + perturb
            
            if isinstance(low, int):
                new_val = int(np.clip(new_val, low, high))
            else:
                new_val = np.clip(new_val, low, high)
            
            neighbor.params[param_key] = new_val
            neighbor_fitness = self.evaluate(neighbor)
            neighbor.fitness = neighbor_fitness
            
            delta = neighbor_fitness - current_fitness
            if delta > 0:
                current_sol = neighbor
                current_fitness = neighbor_fitness
                if current_fitness > best_local_sol.fitness:
                    best_local_sol = copy.deepcopy(current_sol)
            else:
                try:
                    prob = math.exp(delta / temp)
                except OverflowError:
                    prob = 0
                if random.random() < prob:
                    current_sol = neighbor
                    current_fitness = neighbor_fitness
            
            temp *= self.cooling_rate
        
        return best_local_sol

class ChaoticMemeticOptimizer(BaseEstimator, ClassifierMixin):
    def __init__(self, n_population=25, n_generations=12, crossover_rate=0.8,
                 mutation_rate=0.15, elite_size=0.15, chaos_r=3.99, use_chaos=True):
        self.n_population = n_population
        self.n_generations = n_generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.elite_size = int(max(2, n_population * elite_size))
        self.use_chaos = use_chaos
        
        if use_chaos:
            self.chaos = ChaoticMap(r=chaos_r)
        else:
            self.chaos = None
        
        self.best_individual = None
        self.population = []
        self.local_search = None
        self.history = []
        self.feature_names = None
    
    def fit(self, X, y, feature_names=None):
        if hasattr(X, 'toarray'):
            X = X.toarray()
        if isinstance(X, pd.DataFrame):
            X = X.values
        if isinstance(y, pd.Series):
            y = y.values
        
        self.feature_names = feature_names
        n_features = X.shape[1]
        
        self.local_search = LocalSearch_Annealer(X, y)
        
        if self.use_chaos:
            print(f"\n[CM-OPT] Initializing Population of {self.n_population} with CHAOS...")
            self.population = [HGA_Chromosome(n_features, self.chaos) for _ in range(self.n_population)]
        else:
            print(f"\n[CM-OPT] Initializing Population of {self.n_population} with RANDOM...")
            self.population = []
            for _ in range(self.n_population):
                chromo = HGA_Chromosome(n_features, ChaoticMap(), None)
                chromo.features = np.random.randint(0, 2, n_features)
                if np.sum(chromo.features) == 0:
                    chromo.features[np.random.randint(0, n_features)] = 1
                for key, (low, high) in chromo.bounds.items():
                    if isinstance(low, int):
                        chromo.params[key] = np.random.randint(low, high + 1)
                    else:
                        chromo.params[key] = np.random.uniform(low, high)
                self.population.append(chromo)
        
        print("[CM-OPT] Evaluating initial population...")
        for ind in self.population:
            ind.fitness = self.local_search.evaluate(ind)
        
        print(f"\n[CM-OPT] Starting {self.n_generations} generations of evolution...\n")
        for gen in range(self.n_generations):
            self.population.sort(key=lambda x: x.fitness, reverse=True)
            current_best = self.population[0]
            avg_fitness = np.mean([ind.fitness for ind in self.population])
            self.history.append((current_best.fitness, avg_fitness))
            
            print(f"[GEN {gen+1:2d}/{self.n_generations}] "
                  f"Best: {current_best.fitness:.4f} | "
                  f"Avg: {avg_fitness:.4f} | "
                  f"Features: {sum(current_best.features)}/{n_features}")
            
            for i in range(min(3, self.elite_size)):
                refined_ind = self.local_search.optimize(self.population[i])
                if refined_ind.fitness > self.population[i].fitness:
                    self.population[i] = refined_ind
            
            self.population.sort(key=lambda x: x.fitness, reverse=True)
            self.best_individual = copy.deepcopy(self.population[0])
            
            new_population = self.population[:self.elite_size]
            
            while len(new_population) < self.n_population:
                parent1 = self._tournament()
                parent2 = self._tournament()
                
                if self.use_chaos:
                    rnd = self.chaos.next()
                else:
                    rnd = np.random.rand()
                
                if rnd < self.crossover_rate:
                    child1, child2 = self._crossover(parent1, parent2)
                else:
                    child1, child2 = copy.deepcopy(parent1), copy.deepcopy(parent2)
                
                self._mutate(child1)
                self._mutate(child2)
                new_population.extend([child1, child2])
            
            self.population = new_population[:self.n_population]
            
            for ind in self.population:
                if ind.fitness == -float('inf'):
                    ind.fitness = self.local_search.evaluate(ind)
        
        print("\n[CM-OPT] ✅ Optimization Complete!")
        print(f"[CM-OPT] Final Best Fitness: {self.best_individual.fitness:.4f}")
        print(f"[CM-OPT] Selected Features: {sum(self.best_individual.features)}/{n_features}")
        print("[CM-OPT] Training Final Model on Full Dataset...")
        
        features_mask = self.best_individual.features == 1
        X_subset = X[:, features_mask]
        self.final_model = XGBClassifier(**self.best_individual.get_xgb_params())
        self.final_model.fit(X_subset, y)
        self.selected_features_idx = np.where(features_mask)[0]
        
        return self
    
    def predict(self, X):
        if hasattr(X, 'toarray'):
            X = X.toarray()
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        features_mask = self.best_individual.features == 1
        X_subset = X[:, features_mask]
        return self.final_model.predict(X_subset)
    
    def predict_proba(self, X):
        if hasattr(X, 'toarray'):
            X = X.toarray()
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        features_mask = self.best_individual.features == 1
        X_subset = X[:, features_mask]
        return self.final_model.predict_proba(X_subset)
    
    def _tournament(self, k=3):
        if self.use_chaos:
            indices = [int(self.chaos.next() * len(self.population)) for _ in range(k)]
        else:
            indices = np.random.choice(len(self.population), k, replace=False)
        candidates = [self.population[i] for i in indices]
        return max(candidates, key=lambda x: x.fitness)
    
    def _crossover(self, p1, p2):
        c1 = HGA_Chromosome(p1.n_features, self.chaos if self.use_chaos else ChaoticMap(), p1.bounds)
        c2 = HGA_Chromosome(p1.n_features, self.chaos if self.use_chaos else ChaoticMap(), p1.bounds)
        
        mask = np.random.rand(p1.n_features) > 0.5
        c1.features = np.where(mask, p1.features, p2.features)
        c2.features = np.where(mask, p2.features, p1.features)
        
        if self.use_chaos:
            alpha = self.chaos.next()
        else:
            alpha = np.random.rand()
        
        for key in p1.params:
            if isinstance(p1.params[key], int):
                if np.random.rand() > 0.5:
                    c1.params[key], c2.params[key] = p1.params[key], p2.params[key]
                else:
                    c1.params[key], c2.params[key] = p2.params[key], p1.params[key]
            else:
                c1.params[key] = alpha * p1.params[key] + (1-alpha) * p2.params[key]
                c2.params[key] = (1-alpha) * p1.params[key] + alpha * p2.params[key]
        
        return c1, c2
    
    def _mutate(self, child):
        for i in range(child.n_features):
            if self.use_chaos:
                rnd = self.chaos.next()
            else:
                rnd = np.random.rand()
            if rnd < self.mutation_rate:
                child.features[i] = 1 - child.features[i]
        
        if np.sum(child.features) == 0:
            idx = int(np.random.rand() * child.n_features) if not self.use_chaos else int(self.chaos.next() * child.n_features)
            child.features[idx] = 1
        
        for key, (low, high) in child.bounds.items():
            if self.use_chaos:
                rnd = self.chaos.next()
            else:
                rnd = np.random.rand()
            if rnd < self.mutation_rate:
                if self.use_chaos:
                    chaotic_factor = (self.chaos.next() - 0.5) * 2
                else:
                    chaotic_factor = (np.random.rand() - 0.5) * 2
                range_span = high - low
                mutation_step = chaotic_factor * range_span * 0.1
                new_val = child.params[key] + mutation_step
                
                if isinstance(low, int):
                    child.params[key] = int(np.clip(new_val, low, high))
                else:
                    child.params[key] = np.clip(new_val, low, high)

def evaluate_classifier(y_true, y_proba, threshold=0.5):
    from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
    
    y_pred = (y_proba >= threshold).astype(int)
    acc = accuracy_score(y_true, y_pred)
    
    try:
        auc = roc_auc_score(y_true, y_proba)
    except Exception:
        auc = np.nan
    
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    
    sensitivity = tp / (tp + fn + 1e-9)
    specificity = tn / (tn + fp + 1e-9)
    ppv = tp / (tp + fp + 1e-9)
    npv = tn / (tn + fn + 1e-9)
    
    return {
        "accuracy": acc,
        "auc": auc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "ppv": ppv,
        "npv": npv,
        "fp_rate": fp / (fp + tn + 1e-9)
    }

def main():
    print("\n" + "="*70)
    print("MODULE 1: CM-XGBoost (WITH CHAOS)")
    print("="*70)
    
    # Load preprocessed data
    from preprocessing_module import load_preprocessed_data
    data = load_preprocessed_data()
    
    X_train_transformed = data['X_train_transformed']
    X_test_transformed = data['X_test_transformed']
    y_train = data['y_train']
    y_test = data['y_test']
    feature_names_list = data['feature_names']
    
    # Train CM-XGBoost with Chaos
    print("\n[INFO] Training CM-XGBoost WITH CHAOS...")
    cm_optimizer = ChaoticMemeticOptimizer(
        n_population=25,
        n_generations=12,
        crossover_rate=0.8,
        mutation_rate=0.15,
        elite_size=0.15,
        chaos_r=3.99,
        use_chaos=True
    )
    
    start_time_cm = time.time()
    cm_optimizer.fit(X_train_transformed, y_train, feature_names=feature_names_list)
    cm_time = time.time() - start_time_cm
    
    y_proba_test_cm = cm_optimizer.predict_proba(X_test_transformed)[:, 1]
    y_pred_test_cm = cm_optimizer.predict(X_test_transformed)
    
    print(f"[INFO] CM-XGBoost training time: {cm_time:.2f} seconds")
    
    # Evaluate
    cm_test_metrics = evaluate_classifier(y_test, y_proba_test_cm, threshold=0.5)
    
    print("\n" + "="*70)
    print("CM-XGBoost (CHAOS) - TEST SET PERFORMANCE")
    print("="*70)
    for key, val in cm_test_metrics.items():
        print(f"{key.upper():15s}: {val:.4f}")
    print("="*70)
    
    # Save results
    os.makedirs("module_outputs", exist_ok=True)
    
    results = {
        'model_name': 'CM-XGBoost (Chaos)',
        'model': cm_optimizer,
        'metrics': cm_test_metrics,
        'training_time': cm_time,
        'y_proba': y_proba_test_cm,
        'y_pred': y_pred_test_cm,
        'history': cm_optimizer.history,
        'best_params': cm_optimizer.best_individual.get_xgb_params()
    }
    
    with open("module_outputs/module1_cm_chaos_results.pkl", 'wb') as f:
        pickle.dump(results, f)
    
    # Save metrics table
    table_cm_test = pd.DataFrame([cm_test_metrics])
    table_cm_test['Model'] = 'CM-XGBoost (Chaos)'
    table_cm_test['Training_Time_Sec'] = cm_time
    table_cm_test.to_csv("module_outputs/module1_cm_chaos_metrics.csv", index=False)
    
    # Save evolution history
    history_df = pd.DataFrame(cm_optimizer.history, columns=['best_fitness', 'avg_fitness'])
    history_df['generation'] = range(1, len(history_df) + 1)
    history_df.to_csv("module_outputs/module1_cm_evolution_history.csv", index=False)
    
    print("\n[INFO] ✅ Module 1 Complete!")
    print("[INFO] Saved outputs:")
    print("  - module_outputs/module1_cm_chaos_results.pkl")
    print("  - module_outputs/module1_cm_chaos_metrics.csv")
    print("  - module_outputs/module1_cm_evolution_history.csv")
    print("="*70)

if __name__ == "__main__":
    main()
