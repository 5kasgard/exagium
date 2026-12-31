```hypothesis
Model tree (decision tree with linear leaves) combines fast axis-aligned splits with per-leaf logistic regression. On 8x8 optdigits, a shallow tree (depth 2–3) partitions the space into homogeneous regions where simple linear models excel, beating label-gbdt's 0.9791 accuracy at ~5k Ir/item (vs 41k). Failure: dev accuracy ≤0.9791 or Ir/item ≥10k.
```
```python
"""Model tree (decision tree with linear leaves) for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Uses Gini impurity for splits, L2-logistic leaves.
Chooses max_depth on tuning split (last 20%), then trains on all data."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
MIN_SAMPLES_LEAF = 20
MAX_DEPTH_CANDIDATES = [1, 2, 3, 4]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini(y):
    if len(y) == 0: return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def fit_linear(Z, y, C, rng):
    """Fit logistic regression with Adam, return W (k,C), b (C)."""
    n, k = Z.shape
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / max(1, n)))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            gW = z.T @ grad + L2 * W
            gb = grad.sum(0)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return params[0], params[1]

def build_tree(X, y, max_depth, min_samples):
    """Build decision tree using Gini impurity. Returns nodes list.
    Each node: (is_leaf, feature, threshold, left, right, leaf_id)
    leaf_id is index in leaf_models list."""
    n, d = X.shape
    nodes = []
    leaf_models = []
    
    def recurse(indices, depth):
        node_idx = len(nodes)
        nodes.append(None)
        if depth == max_depth or len(indices) < min_samples:
            leaf_id = len(leaf_models)
            leaf_models.append(indices.copy())
            nodes[node_idx] = (True, 0, 0, 0, 0, leaf_id)
            return node_idx
        
        best_gain = -1.0
        best_feat = -1
        best_thresh = -1
        parent_gini = gini(y[indices])
        
        for j in range(d):
            vals = X[indices, j]
            for thresh in range(1, 17):
                left_mask = vals < thresh
                left_idx = indices[left_mask]
                right_idx = indices[~left_mask]
                if len(left_idx) == 0 or len(right_idx) == 0:
                    continue
                n_left, n_right = len(left_idx), len(right_idx)
                g_left = gini(y[left_idx])
                g_right = gini(y[right_idx])
                weighted_gini = (n_left * g_left + n_right * g_right) / (n_left + n_right)
                gain = parent_gini - weighted_gini
                if gain > best_gain + 1e-12:
                    best_gain = gain
                    best_feat = j
                    best_thresh = thresh
        
        if best_gain <= 1e-12:
            leaf_id = len(leaf_models)
            leaf_models.append(indices.copy())
            nodes[node_idx] = (True, 0, 0, 0, 0, leaf_id)
            return node_idx
        
        left_mask = X[indices, best_feat] < best_thresh
        left_idx = indices[left_mask]
        right_idx = indices[~left_mask]
        left_child = recurse(left_idx, depth + 1)
        right_child = recurse(right_idx, depth + 1)
        nodes[node_idx] = (False, best_feat, best_thresh, left_child, right_child, 0)
        return node_idx
    
    recurse(np.arange(n), 0)
    return nodes, leaf_models

def evaluate_tree(nodes, leaf_models, X, y, Z, C, rng):
    n = len(y)
    leaf_W = []
    leaf_b = []
    for indices in leaf_models:
        if len(indices) == 0:
            W = np.zeros((Z.shape[1], C), np.float32)
            b = np.zeros(C, np.float32)
        else:
            W, b = fit_linear(Z[indices], y[indices], C, rng)
        leaf_W.append(W)
        leaf_b.append(b)
    
    correct = 0
    for i in range(n):
        xi = X[i]
        node_idx = 0
        while True:
            is_leaf, feat, thresh, left, right, leaf_id = nodes[node_idx]
            if is_leaf:
                break
            if xi[feat] < thresh:
                node_idx = left
            else:
                node_idx = right
        logits = Z[i] @ leaf_W[leaf_id] + leaf_b[leaf_id]
        pred = np.argmax(logits)
        if pred == y[i]:
            correct += 1
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = len(y)
    
    n_tune = n // 5
    n_train = n - n_tune
    X_train, X_tune = X_raw[:n_train], X_raw[n_train:]
    y_train, y_tune = y[:n_train], y[n_train:]
    
    mu = X_train.mean(axis=0).astype(np.float64)
    sd = X_train.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    
    def encode(X):
        return ((X.astype(np.float64) - mu) / sd).astype(np.float32)
    
    Z_train = encode(X_train)
    Z_tune = encode(X_tune)
    
    rng = np.random.default_rng(SEED)
    
    best_depth = 1
    best_acc = -1.0
    best_nodes = None
    best_leaf_models = None
    
    for max_depth in MAX_DEPTH_CANDIDATES:
        nodes, leaf_models = build_tree(X_train, y_train, max_depth, MIN_SAMPLES_LEAF)
        eval_rng = np.random.default_rng(SEED + max_depth * 1000)
        acc = evaluate_tree(nodes, leaf_models, X_tune, y_tune, Z_tune, C, eval_rng)
        if acc > best_acc:
            best_acc = acc
            best_depth = max_depth
            best_nodes = nodes
            best_leaf_models = leaf_models
    
    mu_full = X_raw.mean(axis=0).astype(np.float64)
    sd_full = X_raw.std(axis=0).astype(np.float64)
    sd_full[sd_full == 0] = 1.0
    
    def encode_full(X):
        return ((X.astype(np.float64) - mu_full) / sd_full).astype(np.float32)
    
    Z_full = encode_full(X_raw)
    
    nodes, leaf_models = build_tree(X_raw, y, best_depth, MIN_SAMPLES_LEAF)
    
    leaf_W = []
    leaf_b = []
    for i, indices in enumerate(leaf_models):
        leaf_rng = np.random.default_rng(SEED + i + 10000)
        if len(indices) == 0:
            W = np.zeros((d, C), np.float32)
            b = np.zeros(C, np.float32)
        else:
            W, b = fit_linear(Z_full[indices], y[indices], C, leaf_rng)
        leaf_W.append(W)
        leaf_b.append(b)
    
    L = len(leaf_W)
    T = np.zeros((L, d, 256, C), dtype=np.float32)
    for leaf in range(L):
        for j in range(d):
            scale = 1.0 / sd_full[j] if sd_full[j] != 0 else 0.0
            offset = -mu_full[j] * scale
            for v in range(256):
                encoded = (v + offset) * scale
                T[leaf, j, v, :] = encoded * leaf_W[leaf, j, :]
    
    bias = np.stack(leaf_b).astype(np.float32)
    
    node_data = bytearray()
    for node in nodes:
        is_leaf, feat, thresh, left, right, leaf_id = node
        node_data += struct.pack("<BBBBiii", 
                                 1 if is_leaf else 0, 
                                 feat if not is_leaf else 0,
                                 thresh if not is_leaf else 0,
                                 0,
                                 left if not is_leaf else 0,
                                 right if not is_leaf else 0,
                                 leaf_id if is_leaf else 0)
    
    node_count = len(nodes)
    out = struct.pack("<5i", 0x4D545245, d, C, L, node_count)
    out += node_data
    out += T.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Model tree (decision tree with linear leaves) for label tasks.
 * ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class per record. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    uint8_t is_leaf;
    uint8_t feature;
    uint8_t threshold;
    uint8_t pad;
    int32_t left;
    int32_t right;
    int32_t leaf_id;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x4D545245) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], L = hd[3], node_count = hd[4];
    if (d != 64 || C != 10 || L < 1 || L > 64 || node_count < 1) {
        fprintf(stderr, "bad header values\n"); return 3; }
    
    Node *nodes = (Node *)(wb + 20);
    long expected_nodes_size = (long)node_count * sizeof(Node);
    float *T = (float *)(wb + 20 + expected_nodes_size);
    long T_floats = (long)L * d * 256 * C;
    float *bias = T + T_floats;
    long bias_floats = (long)L * C;
    long total_expected = 20 + expected_nodes_size + (T_floats + bias_floats) * 4;
    if (nw != total_expected) {
        fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, total_expected); return 3; }
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        int node_idx = 0;
        while (1) {
            Node nd = nodes[node_idx];
            if (nd.is_leaf) {
                int leaf = nd.leaf_id;
                for (int c = 0; c < C; c++) scores[c] = bias[(long)leaf * C + c];
                for (int j = 0; j < d; j++) {
                    uint8_t v = xi[j];
                    const float *t = T + ((long)leaf * d * 256 + (long)j * 256 + v) * C;
                    for (int c = 0; c < C; c++) scores[c] += t[c];
                }
                unsigned char best = 0;
                for (int c = 1; c < C; c++) if (scores[c