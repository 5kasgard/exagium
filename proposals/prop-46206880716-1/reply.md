```hypothesis
Family: label-rf (Random Forest). Random forests handle non-linear interactions in pixel data well and are strong on optdigits. They are fast at inference (tree traversals) and can be tuned on the validation split. If dev accuracy does not exceed label-linear (0.9613) or inference cost exceeds label-gbdt (41742 Ir/item), the family is not competitive.
```
```python
import json, struct, sys
import numpy as np

SEED = 1

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def gini(y):
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def find_best_split(X, y, feature_indices, min_samples_leaf):
    best_gini = 1.0
    best_feat = -1
    best_thresh = -1
    n_samples = len(y)
    C = 10
    for feat in feature_indices:
        vals = X[:, feat]
        for t in range(16):
            mask = vals <= t
            n_left = np.count_nonzero(mask)
            n_right = n_samples - n_left
            if n_left < min_samples_leaf or n_right < min_samples_leaf:
                continue
            left_y = y[mask]
            right_y = y[~mask]
            gini_left = gini(left_y)
            gini_right = gini(right_y)
            weighted_gini = (n_left * gini_left + n_right * gini_right) / n_samples
            if weighted_gini < best_gini:
                best_gini = weighted_gini
                best_feat = feat
                best_thresh = t
    return best_feat, best_thresh, best_gini

def build_tree(X, y, depth, max_depth, min_samples_leaf, n_features, rng, C):
    features = []
    thresholds = []
    lefts = []
    rights = []
    leaf_classes = []
    is_leaf = []
    
    def recurse(indices):
        node_idx = len(features)
        if depth >= max_depth or len(indices) < min_samples_leaf:
            leaf_class = np.bincount(y[indices], minlength=C).argmax()
            features.append(0); thresholds.append(0); lefts.append(0); rights.append(0)
            leaf_classes.append(leaf_class); is_leaf.append(1)
            return node_idx
        if len(np.unique(y[indices])) == 1:
            leaf_class = y[indices[0]]
            features.append(0); thresholds.append(0); lefts.append(0); rights.append(0)
            leaf_classes.append(leaf_class); is_leaf.append(1)
            return node_idx
        feat_choices = rng.choice(X.shape[1], size=n_features, replace=False)
        best_feat, best_thresh, _ = find_best_split(X[indices], y[indices], feat_choices, min_samples_leaf)
        if best_feat == -1:
            leaf_class = np.bincount(y[indices], minlength=C).argmax()
            features.append(0); thresholds.append(0); lefts.append(0); rights.append(0)
            leaf_classes.append(leaf_class); is_leaf.append(1)
            return node_idx
        mask = X[indices, best_feat] <= best_thresh
        left_indices = indices[mask]
        right_indices =