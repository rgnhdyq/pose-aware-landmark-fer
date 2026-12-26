"""Deployable, class-order-safe mixture of independently fitted expression models."""
import numpy as np


class ExpressionEnsemble:
    def __init__(self, models, shares, class_names, scales=None):
        self.classes_ = np.asarray(class_names, dtype=str)
        self.members = []
        if len(models) != len(shares) or not np.isclose(sum(shares), 1.) or min(shares) < 0:
            raise ValueError("Invalid ensemble weights")
        for model, share, scale in zip(models, shares, scales or [{}] * len(models), strict=True):
            if not share:
                continue
            order = list(model.classes_)
            if set(order) != set(self.classes_):
                raise ValueError("Incompatible class sets")
            columns = [order.index(c) for c in self.classes_]
            costs = np.array([scale.get(c, 1.) for c in self.classes_])
            self.members.append((model, float(share), columns, costs))

    def predict_proba(self, X, *, branch_scores=None):
        """Optionally expose nested ensemble scores before their parent reweights them.

        The caller owns the mapping for a single batch. Never cache faces on a model.
        """
        result = np.zeros((len(X), len(self.classes_)))
        for model, share, columns, costs in self.members:
            if branch_scores is not None and isinstance(model, ExpressionEnsemble):
                raw = model.predict_proba(X, branch_scores=branch_scores)
                branch_scores[model] = raw
            else:
                raw = model.predict_proba(X)
            p = raw[:, columns] * costs
            result += share * p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
        return result

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
