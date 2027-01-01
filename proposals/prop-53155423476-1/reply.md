```hypothesis
Family: label-rf (Random Forest, 30 trees, depth 8, sqrt(64)=8 features per split).
Why: Axis-aligned splits on 0-16 pixel values capture local digit structure; bagging reduces variance vs single tree; integer-only inference (feature idx, threshold, leaf counts) is extremely fast.
Failure: If dev accuracy < 0.9791, boosting (gbdt) dominates bagging on this small dataset unless trees are deeper/more numerous.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
N_TREES_GRID = [20, 30, 40]
MAX_DEPTH_GRID = [6, 8, 10]
MIN_SAMPLES_LEAF_GRID = [5, 10]
MAX_FEATURES = 8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class DecisionTree:
    def __init__(self, max_depth=8, min_samples_leaf=5, max_features=8, rng=None):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.rng = rng if rng is not None else np.random.default_rng()
        self.nodes = []

    def _gini(self, y):
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        p = counts / len(y)
        return 1.0 - np.sum(p * p)

    def _best_split(self, X, y, feature_indices):
        best_gini = float('inf')
        best_feat = -1
        best_thresh = -1
        n_samples = len(y)
        for feat in feature_indices:
            vals = X[:, feat]
            for thresh in range(1, 17):
                left_mask = vals < thresh
                right_mask = ~left_mask
                n_left = np.sum(left_mask)
                n_right = np.sum(right_mask)
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue
                gini_left = self._gini(y[left_mask])
                gini_right = self._gini(y[right_mask])
                weighted_gini = (n_left * gini_left + n_right * gini_right) / n_samples
                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_feat = feat
                    best_thresh = thresh
        return best_feat, best_thresh, best_gini

    def _build(self, X, y, depth, node_idx):
        n_samples = len(y)
        if depth >= self.max_depth or n_samples < 2 * self.min_samples_leaf or len(np.unique(y)) == 1:
            counts = np.zeros(10, dtype=np.uint16)
            unique, cnts = np.unique(y, return_counts=True)
            counts[unique] = cnts
            self.nodes[node_idx] = {
                'feature': 0, 'threshold': 0, 'left': -1, 'right': -1,
                'is_leaf': True, 'counts': counts
            }
            return

        n_features = X.shape[1]
        feat_indices = self.rng.choice(n_features, self.max_features, replace=False)
        feat, thresh, _ = self._best_split(X, y, feat_indices)

        if feat == -1:
            counts = np.zeros(10, dtype=np.uint16)
            unique, cnts = np.unique(y, return_counts=True)
            counts[unique] = cnts
            self.nodes[node_idx] = {
                'feature': 0, 'threshold': 0, 'left': -1, 'right': -1,
                'is_leaf': True, 'counts': counts
            }
            return

        left_mask = X[:, feat] < thresh
        right_mask = ~left_mask

        left_idx = len(self.nodes)
        self.nodes.append(None)
        right_idx = len(self.nodes)
        self.nodes.append(None)

        self.nodes[node_idx] = {
            'feature': feat, 'threshold': thresh,
            'left': left_idx, 'right': right_idx,
            'is_leaf': False, 'counts': np.zeros(10, dtype=np.uint16)
        }

        self._build(X[left_mask], y[left_mask], depth + 1, left_idx)
        self._build(X[right_mask], y[right_mask], depth + 1, right_idx)

    def fit(self, X, y):
        self.nodes = [None]
        self._build(X, y, 0, 0)
        return self

    def predict_one(self, x):
        node_idx = 0
        while True:
            node = self.nodes[node_idx]
            if node['is_leaf']:
                return node['counts']
            if x[node['feature']] < node['threshold']:
                node_idx = node['left']
            else:
                node_idx = node['right']

class RandomForest:
    def __init__(self, n_trees=30, max_depth=8, min_samples_leaf=5, max_features=8, seed=1):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.seed = seed
        self.trees = []

    def fit(self, X, y):
        n_samples = len(X)
        master_rng = np.random.default_rng(self.seed)
        tree_seeds = master_rng.integers(0, 2**32, self.n_trees, dtype=np.uint32)
        for tree_seed in tree_seeds:
            rng = np.random.default_rng(tree_seed)
            idx = rng.integers(0, n_samples, n_samples)
            X_boot, y_boot = X[idx], y[idx]
            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                rng=rng
            )
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)
        return self

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X_all)
    n_tune = n // 5
    tune_idx = slice(n - n_tune, n)
    train_idx = slice(0, n - n_tune)
    X_train, y_train = X_all[train_idx], y_all[train_idx]
    X_tune, y_tune = X_all[tune_idx], y_all[tune_idx]

    best_acc = -1
    best_params = None
    for n_trees in N_TREES_GRID:
        for max_depth in MAX_DEPTH_GRID:
            for min_samples_leaf in MIN_SAMPLES_LEAF_GRID:
                rf = RandomForest(n_trees=n_trees, max_depth=max_depth,
                                  min_samples_leaf=min_samples_leaf,
                                  max_features=MAX_FEATURES, seed=SEED)
                rf.fit(X_train, y_train)
                votes = np.zeros((len(X_tune), 10), dtype=np.uint32)
                for tree in rf.trees:
                    for i, x in enumerate(X_tune):
                        votes[i] += tree.predict_one(x)
                pred = np.argmax(votes, axis=1)
                acc = np.mean(pred == y_tune)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (n_trees, max_depth, min_samples_leaf)

    n_trees, max_depth, min_samples_leaf = best_params
    rf = RandomForest(n_trees=n_trees, max_depth=max_depth,
                      min_samples_leaf=min_samples_leaf,
                      max_features=MAX_FEATURES, seed=SEED)
    rf.fit(X_all, y_all)

    out = struct.pack("<5i", 0x52463130, n_trees, max_depth, X_all.shape[1], 10)
    for tree in rf.trees:
        nodes = tree.nodes
        out +=