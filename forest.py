"""Weight-steered random forest.

A normal random forest gives every parameter the same chance of being looked at by each tree.
Here each tree is given a random subset of the parameters, and a parameter's chance of being in
that subset is proportional to the weight HR assigned to it. High-weight parameters therefore
appear in more trees and have more say in the final vote; the trees themselves still learn the
actual decision rules from HR's past outcomes.

Kept in its own module so saved models (joblib/pickle) load no matter how the app is started.
"""
import math

import numpy as np
from sklearn.tree import DecisionTreeClassifier


class WeightedForest:
    def __init__(self, n_trees=300, random_state=42):
        self.n_trees = n_trees
        self.random_state = random_state

    def fit(self, X, y, weights):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        w = np.asarray(weights, dtype=float)
        if X.shape[1] != len(w) or np.any(w <= 0):
            raise ValueError("Every feature needs a positive weight.")
        n_rows, n_feat = X.shape
        p = w / w.sum()
        # Half the parameters per tree (at least 1), so weights decide which ones a tree sees.
        self.k_ = max(1, math.ceil(n_feat / 2))
        rng = np.random.default_rng(self.random_state)

        self.trees_ = []
        usage = np.zeros(n_feat)
        importance = np.zeros(n_feat)
        for _ in range(self.n_trees):
            feats = np.sort(rng.choice(n_feat, size=self.k_, replace=False, p=p))
            # Bootstrap sample; retry so each tree sees both classes when possible.
            for _attempt in range(20):
                idx = rng.integers(0, n_rows, n_rows)
                if len(np.unique(y[idx])) == 2:
                    break
            else:
                idx = np.arange(n_rows)
            tree = DecisionTreeClassifier(class_weight="balanced",
                                          random_state=int(rng.integers(0, 2**31 - 1)))
            tree.fit(X[idx][:, feats], y[idx])
            self.trees_.append((feats, tree))
            usage[feats] += 1
            importance[feats] += tree.feature_importances_

        self.n_features_ = n_feat
        self.usage_ = usage / self.n_trees                      # share of trees using each feature
        total = importance.sum()
        self.importance_ = importance / total if total > 0 else usage / usage.sum()
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        p1 = np.zeros(len(X))
        for feats, tree in self.trees_:
            classes = list(tree.classes_)
            if 1 in classes:
                p1 += tree.predict_proba(X[:, feats])[:, classes.index(1)]
        p1 /= len(self.trees_)
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))
