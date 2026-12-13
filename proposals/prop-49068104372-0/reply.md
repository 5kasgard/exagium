```hypothesis
Family: label-rf (Random Forest). Optdigits has spatial structure (8x8 pixels) where tree splits on local pixel patterns capture non-linear boundaries better than linear models. Grid search on tuning split (last 20% of train) selects n_trees, max_depth, min_samples_leaf, n_features_per_split. Inference traverses each tree (few dozen nodes) and majority-votes; cost scales linearly with n_trees * depth. Beats label-linear (0.9613) if dev accuracy >= 0.965 at similar or lower Ir/item; fails if accuracy <= 0.962 or cost > 2x label-linear.
```
```python
"""Random Forest for label tasks with fixed-size byte items (optdigits).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Grid search on tuning split (last 20%).
Exports forest as flat node arrays per tree."""
import json, struct, sys
import numpy as np

SEED = 1
TREES_GRID = [5, 10, 20]
DEPTH_GRID = [8, 10, 12, 15]
MIN_LEAF_GRID = [1, 2, 5]
NFEAT_GRID = [4, 8, 16]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

class Node:
    __slots__ = ('feature', 'threshold', 'left', 'right', 'is_leaf', 'class_label')
    def __init__(self, feature=-1, threshold=-1, left=-1, right=-1, is_leaf=False, class_label=0):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.is_leaf = is_leaf
        self.class_label = class_label

def gini(y):
    if len(y) == 0: return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, n_classes, feature_indices, rng):
    best_gain = -1.0
    best_feat = -1
    best_thresh = -1
    parent_gini = gini(y)
    n_samples = len(y)
    for f in feature_indices:
        vals = X[:, f]
        for t in range(16):
            left_mask = vals <= t
            right_mask = ~left_mask
            n_left = np.sum(left_mask)
            n_right = n_samples - n_left
            if n_left == 0 or n_right == 0:
                continue
            gain = parent_gini - (n_left/n_samples)*gini(y[left_mask]) - (n_right/n_samples)*gini(y[right_mask])
            if gain > best_gain:
                best_gain = gain
                best_feat = f
                best_thresh = t
    return best_feat, best_thresh, best_gain

def build_tree(X, y, n_classes, max_depth, min_samples_leaf, n_features, rng, depth=0):
    n_samples = len(y)
    if depth >= max_depth or n_samples < 2*min_samples_leaf or gini(y) == 0.0:
        cls = int(np.bincount(y, minlength=n_classes).argmax())
        return Node(is_leaf=True, class_label=cls)
    all_feats = np.arange(X.shape[1])
    rng.shuffle(all_feats)
    feat_subset = all_feats[:n_features]
    feat, thresh, gain = best_split(X, y, n_classes, feat_subset, rng)
    if gain <= 0 or feat == -1:
        cls = int(np.bincount(y, minlength=n_classes).argmax())
        return Node(is_leaf=True, class_label=cls)
    left_mask = X[:, feat] <= thresh
    right_mask = ~left_mask
    if np.sum(left_mask) < min_samples_leaf or np.sum(right_mask) < min_samples_leaf:
        cls = int(np.bincount(y, minlength=n_classes).argmax())
        return Node(is_leaf=True, class_label=cls)
    left_node = build_tree(X[left_mask], y[left_mask], n_classes, max_depth, min_samples_leaf, n_features, rng, depth+1)
    right_node = build_tree(X[right_mask], y[right_mask], n_classes, max_depth, min_samples_leaf, n_features, rng, depth+1)
    return Node(feature=feat, threshold=thresh, left=left_node, right=right_node)

def flatten_tree(node, nodes_list):
    idx = len(nodes_list)
    if node.is_leaf:
        nodes_list.append((-1, -1, -1, node.class_label))
    else:
        nodes_list.append((node.feature, node.threshold, -2, -2))
        left_idx = flatten_tree(node.left, nodes_list)
        right_idx = flatten_tree(node.right, nodes_list)
        nodes_list[idx] = (node.feature, node.threshold, left_idx, right_idx)
    return idx

def train_forest(X, y, n_classes, n_trees, max_depth, min_samples_leaf, n_features, seed):
    trees = []
    for t in range(n_trees):
        rng = np.random.default_rng(seed + t + 1000)
        n = len(y)
        idx = rng.integers(0, n, n)
        X_boot, y_boot = X[idx], y[idx]
        root = build_tree(X_boot, y_boot, n_classes, max_depth, min_samples_leaf, n_features, rng)
        nodes = []
        flatten_tree(root, nodes)
        trees.append(nodes)
    return trees

def predict_tree(nodes, x):
    idx = 0
    while True:
        feat, thresh, left, right = nodes[idx]
        if left == -1:
            return right
        if x[feat] <= thresh:
            idx = left
        else:
            idx = right

def predict_forest(trees, X):
    n_samples = X.shape[0]
    preds = np.zeros(n_samples, dtype=np.int32)
    for i in range(n_samples):
        votes = np.zeros(10, dtype=np.int32)
        for nodes in trees:
            c = predict_tree(nodes, X[i])
            votes