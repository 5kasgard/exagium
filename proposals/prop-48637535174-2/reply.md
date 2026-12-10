```hypothesis
We propose label-gbdt2: a small gradient-boosted decision tree ensemble (10–30 trees, depth 3–4) trained on the raw 14-byte features (categorical treated as ordinal). Trees capture non-linear interactions that linear models miss, while few trees keep inference fast. Hyperparameters (n_trees, max_depth, learning_rate) are chosen on the last 20% of train.in, then the model is retrained on all data. Expected outcome: dev accuracy > 0.8524 (label-linear) with Ir/item < 2000. If accuracy does not exceed label-linear or cost exceeds label-mlp16, the hypothesis fails.
```

```python
"""Gradient-boosted decision trees for Adult income classification.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
np.random.seed(SEED)

# Hyperparameter grid for tuning split
GRID = [
    {"n_trees": 10, "max_depth": 3, "lr": 0.1},
    {"n_trees": 20, "max_depth": 3, "lr": 0.1},
    {"n_trees": 30, "max_depth": 3, "lr": 0.1},
    {"n_trees": 10, "max_depth": 4, "lr": 0.05},
    {"n_trees": 20, "max_depth": 4, "lr": 0.05},
    {"n_trees": 30, "max_depth": 4, "lr": 0.05},
]

MIN_SAMPLES_LEAF = 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def log_loss_grad_hess(y, p):
    """Gradients and hessians for logistic loss: p = sigmoid(pred)"""
    grad = p - y
    hess = p * (1.0 - p)
    return grad.astype(np.float32), hess.astype(np.float32)


def find_best_split(X_idx, grad, hess, n_features):
    """Return (best_feature, best_threshold, best_gain, left_mask) or None."""
    total_grad = grad.sum()
    total_hess = hess.sum()
    if total_hess == 0:
        return None
    best_gain = 0.0
    best_feature = -1
    best_threshold = -1
    best_left_mask = None

    for f in range(n_features):
        vals = X_idx[:, f]  # uint8
        # Histogram of grad and hess per value (0..255)
        hist_grad = np.bincount(vals, weights=grad, minlength=256)
        hist_hess = np.bincount(vals, weights=hess, minlength=256)
        # Cumulative sums for left side (<= t)
        cum_grad = np.cumsum(hist_grad[:-1])  # up to 254
        cum_hess = np.cumsum(hist_hess[:-1])
        right_grad = total_grad - cum_grad
        right_hess = total_hess - cum_hess
        # Avoid division by zero
        mask = (cum_hess > 0) & (right_hess > 0)
        if not mask.any():
            continue
        gain = np.zeros(255, dtype=np.float32)
        gain[mask] = (cum_grad[mask] ** 2 / cum_hess[mask] +
                      right_grad[mask] ** 2 / right_hess[mask] -
                      total_grad ** 2 / total_hess)
        # Enforce min samples leaf (count)
        left_count = np.cumsum(np.bincount(vals, minlength=256)[:-1])
        right_count = len(vals) - left_count
        mask &= (left_count >= MIN_SAMPLES_LEAF) & (right_count >= MIN_SAMPLES_LEAF)
        if not mask.any():
            continue
        idx = np.argmax(gain * mask)
        if gain[idx] > best_gain:
            best_gain = gain[idx]
            best_feature = f
            best_threshold = idx
            best_left_mask = vals <= idx
    if best_gain <= 0:
        return None
    return best_feature, best_threshold, best_gain, best_left_mask


class Tree:
    __slots__ = ("nodes",)  # list of dicts: {'left','right','feature','threshold','value'}

    def __init__(self):
        self.nodes = []

    def add_node(self, left, right, feature, threshold, value):
        self.nodes.append((left, right, feature, threshold, value))

    def predict(self, x):
        """x: array of 14 uint8"""
        node_idx = 0
        while True:
            left, right, feature, threshold, value = self.nodes[node_idx]
            if left == -1:  # leaf
                return value
            if x[feature] <= threshold:
                node_idx = left
            else:
                node_idx = right


def fit_tree(X, grad, hess, max_depth):
    """Build a single regression tree for gradients."""
    tree = Tree()
    n_samples = X.shape[0]
    # Stack for recursive building: (node_idx, sample_indices, depth)
    # We'll build nodes in a list and use indices.
    # Start with root node covering all samples.
    root_indices = np.arange(n_samples, dtype=np.int32)
    # We'll use a queue of (node_idx, indices, depth)
    queue = [(0, root_indices, 0)]
    # Pre-allocate node list; we'll append as we go.
    # Each node will be filled later when we know if it's leaf or split.
    # We'll store temporary info in a list of dicts.
    node_info = [None]  # placeholder for root at index 0

    while queue:
        node_idx, indices, depth = queue.pop(0)
        if len(indices) < 2 * MIN_SAMPLES_LEAF or depth == max_depth:
            # Make leaf
            g = grad[indices].sum()
            h = hess[indices].sum()
            value = g / h if h != 0 else 0.0
            node_info[node_idx] = (-1, -1, 0, 0, value)
            continue

        X_sub = X[indices]
        g_sub = grad[indices]
        h_sub = hess[indices]
        res = find_best_split(X_sub, g_sub, h_sub, X.shape[1])
        if res is None:
            g = g_sub.sum()
            h = h_sub.sum()
            value = g / h if h != 0 else 0.0
            node_info[node_idx] = (-1, -1, 0, 0, value)
            continue

        feature, threshold, gain, left_mask = res
        left_indices = indices[left_mask]
        right_indices = indices[~left_mask]

        # Create internal node
        left_node_idx = len(node_info)
        right_node_idx = left_node_idx + 1
        node_info[node_idx] = (left_node_idx, right_node_idx, feature, threshold, 0.0)
        node_info.append(None)  # placeholder for left
        node_info.append(None)  # placeholder for right

        queue.append((left_node_idx, left_indices, depth + 1))
        queue.append((right_node_idx, right_indices, depth + 1))

    # Convert node_info to Tree
    for left, right, feature, threshold, value in node_info:
        tree.add_node(left, right, feature, threshold, value)
    return tree


def train_gbdt(X, y, n_trees, max_depth, lr):
    """Train GBDT ensemble."""
    n = X.shape[0]
    # Initial bias: log odds
    pos = y.sum()
    init_bias = math.log(pos / (n - pos)) if pos > 0 and pos < n else 0.0
    preds = np.full(n, init_bias, dtype=np.float32)

    trees = []
    for _ in range(n_trees):
        p = sigmoid(preds)
        grad, hess = log_loss_grad_hess(y, p)
        tree = fit_tree(X, grad, hess, max_depth)
        trees.append(tree)
        # Update predictions
        for i in range(n):
            preds[i] += lr * tree.predict(X[i])
    return trees, init_bias


def evaluate(trees, init_bias, lr, X, y):
    n = X.shape[0]
    correct = 0
    for i in range(n):
        pred = init_bias
        for tree in trees:
            pred += lr * tree.predict(X[i])
        prob = sigmoid(pred)
        pred_class = 1 if prob >= 0.5 else 0
        if pred_class == y[i]:
            correct += 1
    return correct / n


def save_model(trees, init_bias, lr, n_features, max_depth, path):
    n_trees = len(trees)
    magic = 0x54424447  # 'GDBT' little-endian
    with open(path, "wb") as f:
        f.write(struct.pack("<Iiiiffi", magic, n_trees, max_depth, lr, init_bias, n_features))
        for tree in trees:
            nodes = tree.nodes
            f.write(struct.pack("<i", len(nodes)))
            for left, right, feature, threshold, value in nodes:
                f.write(struct.pack("<iiBbf", left, right, feature, threshold, value))


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    n_total = X.shape[0]
    n_val = n_total // 5
    train_idx = np.arange(n_total - n_val, dtype=np.int32)
    val_idx = np.arange(n_total - n_val, n_total, dtype=np.int32)

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    best_acc = -1.0
    best_params = None
    best_trees = None
    best_bias = 0.0

    for params in GRID:
        trees, init_bias = train_gbdt(X_train, y_train, params["n_trees"], params["max_depth"], params["lr"])
        acc = evaluate(trees, init_bias, params["lr"], X_val, y_val)
        if acc > best_acc:
            best_acc = acc
            best_params = params
            best_trees = trees
            best_bias = init_bias

    # Retrain on full data with best params
    final_trees, final_bias = train_gbdt(X, y, best_params["n_trees"], best_params["max_depth"], best_params["lr"])
    save_model(final_trees, final_bias, best_params["lr"], X.shape[1], best_params["max_depth"], sys.argv[4])


if __name__ == "__main__":
    main()
```

```c
/* Gradient-boosted decision trees inference for label tasks.
 * ./infer weights.bin in.rec N
 * Input record: 14 bytes (uint8). Output record: 1 byte class (0/1). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

typedef struct {
    int32_t left;
    int32_t right;
    uint8_t feature;
    uint8_t threshold;
    float leaf_value;
} Node;

typedef struct {
    int n_nodes;
    Node *nodes;
} Tree;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 28) { fprintf(stderr, "weights too small\n"); return 3; }

    // Parse header
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x54424447) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t n_trees = *(int32_t*)(wb + 4);
    int32_t max_depth = *(int32_t*)(wb + 8);
    float lr = *(float*)(wb + 12);
    float init_bias = *(float*)(wb + 16);
    int32_t n_features = *(int32_t*)(wb + 20);
    if (n_features != 14) { fprintf(stderr, "unexpected n_features\n"); return 3; }

    unsigned char *ptr = wb + 24;
    long remaining = nw - 24;
    Tree *trees = malloc(n_trees * sizeof(Tree));
    for (int t = 0; t < n_trees; t++) {
        if (remaining < 4) { fprintf(stderr, "truncated tree count\n"); return 3; }
        int32_t n_nodes = *(int32_t*)ptr;
        ptr += 4; remaining -= 4;
        if (remaining < (long)n_nodes * 14) { fprintf(stderr, "truncated nodes\n"); return 3; }
        trees[t].n_nodes = n_nodes;
        trees[t].nodes = malloc(n_nodes * sizeof(Node));
        for (int i = 0; i < n_nodes; i++) {
            Node *nd = &trees[t].nodes[i];
            nd->left = *(int32_t*)ptr; ptr += 4;
            nd->right = *(int32_t*)ptr; ptr += 4;
            nd->feature = *ptr++; nd->threshold = *ptr++;
            nd->leaf_value = *(float*)ptr; ptr += 4;
        }
        remaining -= (long)n_nodes * 14;
    }
    free(wb);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 14) { fprintf(stderr, "item %ld is %u bytes, not 14\n", i, k); return 3; }

        float pred = init_bias;
        for (int t = 0; t < n_trees; t++) {
            int node_idx = 0;
            while (1) {
                Node *nd = &trees[t].nodes[node_idx];
                if (nd->left == -1) { // leaf
                    pred += lr * nd->leaf_value;
                    break;
                }
                if (xi[nd->feature] <= nd->threshold)
                    node_idx = nd->left;
                else
                    node_idx = nd->right;
            }
        }
        float prob = 1.0f / (1.0f + expf(-pred));
        out_byte = (prob >= 0.5f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }

    for (int t = 0; t < n_trees; t++) free(trees[t].nodes);
    free(trees);
    if (x) free(x);
    return 0;
}
```