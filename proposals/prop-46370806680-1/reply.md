```hypothesis
Family: label-tree (single CART decision tree). The 8x8 optdigits pixels have strong spatial thresholds (e.g., "pixel (3,4) > 8") that a tree captures naturally, while linear models need many interactions. A depth-10 tree uses ~10 integer comparisons per item, far fewer ops than label-linear's 640 float adds. If dev accuracy does not exceed 0.9613, it shows trees need ensembles (gbdt) for this task.
```
```python
"""label-tree: single CART decision tree for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Uses histogram-based splitting on 0-16 pixel values.
Tunes max_depth on last 20% of train, then trains on all data."""
import json, struct, sys
import numpy as np

SEED = 1
MIN_SAMPLES_SPLIT = 20
MIN_SAMPLES_LEAF = 10
MIN_IMPURITY_DECREASE = 1e-7
MAX_DEPTH_CANDIDATES = list(range(5, 16))  # 5 to 15

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini_impurity(counts):
    n = counts.sum()
    if n == 0:
        return 0.0
    p = counts / n
    return 1.0 - np.sum(p * p)

def build_tree(X, y, max_depth):
    n_samples, n_features = X.shape
    n_classes = 10
    nodes = [[0, 0, 0, 0, 0, 0]]  # root placeholder
    stack = [(0, np.arange(n_samples, dtype=np.int32), 0)]
    
    while stack:
        node_idx, indices, depth = stack.pop()
        n = len(indices)
        class_counts = np.bincount(y[indices], minlength=n_classes)
        if depth >= max_depth or n < MIN_SAMPLES_SPLIT:
            leaf_class = int(np.argmax(class_counts))
            nodes[node_idx] = [1, 0, 0, leaf_class, 0, 0]
            continue
        
        parent_gini = gini_impurity(class_counts)
        best_gain = -1.0
        best_feature = -1
        best_threshold = -1
        
        for f in range(n_features):
            hist = np.zeros((17, n_classes), dtype=np.int32)
            vals = X[indices, f]
            for v in range(17):
                mask = (vals == v)
                if np.any(mask):
                    hist[v] = np.bincount(y[indices][mask], minlength=n_classes)
            
            left_counts = np.zeros(n_classes, dtype=np.int32)
            for t in range(16):
                left_counts += hist[t]
                left_n = left_counts.sum()
                right_n = n - left_n
                if left_n < MIN_SAMPLES_LEAF or right_n < MIN_SAMPLES_LEAF:
                    continue
                left_gini = gini_impurity(left_counts)
                right_counts = class_counts - left_counts
                right_gini = gini_impurity(right_counts)
                gain = parent_gini - (left_n / n) * left_gini - (right_n / n) * right_gini
                if gain > best_gain + 1e-9:
                    best_gain = gain
                    best_feature = f
                    best_threshold = t
        
        if best_gain < MIN_IMPURITY_DECREASE or best_feature == -1:
            leaf_class = int(np.argmax(class_counts))
            nodes[node_idx] = [1, 0, 0, leaf_class, 0, 0]
            continue
        
        left_mask = (X[indices, best_feature] <= best_threshold)
        left_indices = indices[left_mask]
        right_indices = indices[~left_mask]
        
        left_idx = len(nodes)
        nodes.append([0, 0, 0, 0, 0, 0])
        right_idx = len(nodes)
        nodes.append([0, 0, 0, 0, 0, 0])
        
        nodes[node_idx] = [0, best_feature, best_threshold, 0, left_idx, right_idx]
        stack.append((right_idx, right_indices, depth + 1))
        stack.append((left_idx, left_indices, depth + 1))
    
    return nodes

def evaluate_tree(nodes, X, y):
    n = X.shape[0]
    correct = 0
    for i in range(n):
        xi = X[i]
        node_idx = 0
        while True:
            node = nodes[node_idx]
            if node[0] == 1:
                pred = node[3]
                break
            f, th = node[1], node[2]
            if xi[f] <= th:
                node_idx = node[4]
            else:
                node_idx = node[5]
        if pred == y[i]:
            correct += 1
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X_all)
    split_idx = int(0.8 * n)
    X_train, X_tune = X_all[:split_idx], X_all[split_idx:]
    y_train, y_tune = y_all[:split_idx], y_all[split_idx:]
    
    best_depth = 5
    best_acc = -1.0
    for depth in MAX_DEPTH_CANDIDATES:
        nodes = build_tree(X_train, y_train, depth)
        acc = evaluate_tree(nodes, X_tune, y_tune)
        if acc > best_acc:
            best_acc = acc
            best_depth = depth
    
    final_nodes = build_tree(X_all, y_all, best_depth)
    
    num_nodes = len(final_nodes)
    out = bytearray()
    out += struct.pack("<4sIII", b"TREE", num_nodes, 64, 10)
    for node in final_nodes:
        is_leaf, feature, threshold, cls, left, right = node
        out += struct.pack("<BBBBI I", is_leaf, feature, threshold, cls, left, right)
    
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-tree: single CART decision tree inference. ./infer weights.bin in.rec N */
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

typedef struct __attribute__((packed)) {
    uint8_t is_leaf;
    uint8_t feature;
    uint8_t threshold;
    uint8_t class;
    uint32_t left;
    uint32_t right;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    if (w[0]!='T' || w[1]!='R' || w[2]!='E' || w[3]!='E') { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t *hdr = (uint32_t*)(w + 4);
    uint32_t num_nodes = hdr[0];
    uint32_t num_features = hdr[1];
    uint32_t num_classes = hdr[2];
    if (num_features != 64 || num_classes != 10) { fprintf(stderr, "bad dims\n"); return 3; }
    if (nw != 16 + num_nodes * 12) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node*)(w + 16);
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        uint32_t node_idx = 0;
        while (1) {
            Node *n = &nodes[node_idx];
            if (n->is_leaf) {
                unsigned char best = n->class;
                put_rec(stdout, &best, 1);
                break;
            }
            if (xi[n->feature] <= n->threshold) {
                node_idx = n->left;
            } else {
                node_idx = n->right;
            }
        }
    }
    return 0;
}
```