"""
dbo.py — Dung Beetle Optimizer (DBO) for Feature Selection
Bio-inspired metaheuristic algorithm for selecting the optimal feature subset.
Reference: Xue & Shen (2022), "Dung Beetle Optimizer: a new meta-heuristic algorithm
           for global optimization", Journal of Supercomputing.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score


# ── Helper: Fitness Function ───────────────────────────────────────────────────
def fitness_function(features_selected, labels, n_folds=3):
    """
    Evaluate selected features with a lightweight LR classifier.
    Lower = better (minimisation problem).
    """
    if features_selected.shape[1] == 0:
        return 1.0
    scaler = StandardScaler()
    X_sc = scaler.fit_transform(features_selected)
    clf  = LogisticRegression(max_iter=200, solver='lbfgs', C=1.0)
    try:
        scores = cross_val_score(clf, X_sc, labels, cv=n_folds, scoring='accuracy')
        return 1.0 - scores.mean()   # minimise error
    except Exception:
        return 1.0


# ── Dung Beetle Optimizer ──────────────────────────────────────────────────────
class DungBeetleOptimizer:
    """
    DBO for binary feature selection.

    Agents:
      - Ball-rolling beetles  (exploration, 40%)
      - Brood-caring beetles  (local search, 30%)
      - Foraging beetles      (exploitation, 30%)

    Positions are real-valued in [0,1]; a sigmoid > 0.5 selects a feature.
    """

    def __init__(
        self,
        n_agents:   int   = 30,
        n_iter:     int   = 60,
        n_features: int   = 1792,
        k_selected: int   = 512,   # target number of features to keep
        seed:       int   = 42,
    ):
        self.n_agents   = n_agents
        self.n_iter     = n_iter
        self.n_features = n_features
        self.k_selected = k_selected
        self.rng        = np.random.default_rng(seed)

        # -- proportion split
        self.n_ball    = int(0.4 * n_agents)
        self.n_brood   = int(0.3 * n_agents)
        self.n_forage  = n_agents - self.n_ball - self.n_brood

        self.best_pos  = None
        self.best_fit  = np.inf
        self.history   = []          # fitness at each iteration
        self.n_selected_history = [] # how many features selected per iteration

    # ── Helpers ──────────────────────────────────────────────────────────────
    @staticmethod
    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -10, 10)))

    def _to_binary(self, pos):
        """Probabilistic binarization; always keep exactly k_selected features."""
        probs = self._sigmoid(pos)
        # rank-based: select top-k_selected by probability
        idx = np.argsort(probs)[::-1][:self.k_selected]
        mask = np.zeros(self.n_features, dtype=bool)
        mask[idx] = True
        return mask

    def _evaluate(self, pos, X_train, y_train):
        mask = self._to_binary(pos)
        if mask.sum() == 0:
            return 1.0
        return fitness_function(X_train[:, mask], y_train)

    # ── Initialise ────────────────────────────────────────────────────────────
    def _init_population(self):
        # Initialise with small random values (±2)
        return self.rng.uniform(-2, 2, (self.n_agents, self.n_features))

    # ── Update rules ─────────────────────────────────────────────────────────
    def _update_ball_rollers(self, pop, fit, t):
        """Ball-rolling: global exploration using a deflection angle."""
        alpha = 1.0 - t / self.n_iter     # decrease over time
        for i in range(self.n_ball):
            delta = self.rng.standard_normal(self.n_features)
            pop[i] = pop[i] + alpha * delta
        return pop

    def _update_brood_beetles(self, pop, fit, best_pos, t):
        """Brood-caring: local search around best position."""
        beta = 0.5 * (1.0 - t / self.n_iter)
        for i in range(self.n_ball, self.n_ball + self.n_brood):
            r = self.rng.uniform(0.5, 1.5)
            pop[i] = best_pos + r * beta * (pop[i] - best_pos)
        return pop

    def _update_foragers(self, pop, fit, best_pos, t):
        """Foraging: exploitation toward best with random perturbation."""
        c = 0.2
        for i in range(self.n_ball + self.n_brood, self.n_agents):
            r1 = self.rng.random(self.n_features)
            r2 = self.rng.random(self.n_features)
            pbest = pop[np.argmin(fit)]
            pop[i] = pop[i] + c * r1 * (pbest - pop[i]) + c * r2 * (best_pos - pop[i])
        return pop

    # ── Main Optimisation Loop ────────────────────────────────────────────────
    def optimize(self, X_train: np.ndarray, y_train: np.ndarray):
        """
        Run DBO optimisation.
        Args:
            X_train: (N_train, n_features) feature matrix
            y_train: (N_train,) binary labels (0=good, 1=defect)
        Returns:
            selected_mask: bool array of shape (n_features,)
            history      : list of best fitness per iteration
        """
        print(f"[DBO] Starting optimisation: {self.n_agents} agents, {self.n_iter} iterations")
        pop = self._init_population()
        fit = np.array([self._evaluate(pop[i], X_train, y_train) for i in range(self.n_agents)])

        best_idx = np.argmin(fit)
        self.best_pos = pop[best_idx].copy()
        self.best_fit = fit[best_idx]
        self.history  = [1.0 - self.best_fit]
        self.n_selected_history = [self.k_selected]

        for t in range(1, self.n_iter + 1):
            pop = self._update_ball_rollers(pop, fit, t)
            pop = self._update_brood_beetles(pop, fit, self.best_pos, t)
            pop = self._update_foragers(pop, fit, self.best_pos, t)

            # Clip to reasonable range
            pop = np.clip(pop, -6, 6)

            # Evaluate
            for i in range(self.n_agents):
                f = self._evaluate(pop[i], X_train, y_train)
                if f < fit[i]:
                    fit[i] = f
                if f < self.best_fit:
                    self.best_fit = f
                    self.best_pos = pop[i].copy()

            self.history.append(1.0 - self.best_fit)
            self.n_selected_history.append(self.k_selected)

            if t % 10 == 0 or t == 1:
                print(f"  [DBO] Iter {t:3d}/{self.n_iter}  best_acc={1-self.best_fit:.4f}  selected={self.k_selected}")

        selected_mask = self._to_binary(self.best_pos)
        print(f"[DBO] Done. Best accuracy={1-self.best_fit:.4f}, Features selected={selected_mask.sum()}")
        return selected_mask, self.history
