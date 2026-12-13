```hypothesis
Family: label-tree (single CART decision tree with histogram-based splitting on quantized bytes).
Why: Adult has strong non-linear thresholds (e.g., capital-gain/loss, hours-per-week) that linear models miss; a tuned tree captures these with minimal depth. Inference is a tight loop of byte comparisons (≤25 steps), costing ~1-2× label-linear.
Failure signal: dev accuracy ≤0.8524 or Ir/item >1500 (2× label-linear).
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
np.random.seed(SEED)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_tree(X, y, depth, max_depth, min_samples_leaf):
    n = len(y)
    counts = np.bincount(y, minlength=2)
    if depth >= max_depth or n < min_samples_leaf or counts[0] == 0 or counts[1] == 0:
        return {"leaf": True, "class": int(np.argmax(counts))}
    best_gini = 1.0
    best_feature = -1
    best_threshold = -1
    for j in range(X.shape[1]):
        mask0 = (y == 0)
        mask1 = (y == 1)
        if not mask0.any() or not mask1.any():
            continue
        hist0 = np.bincount(X[mask0, j], minlength=256)
        hist1 = np.bincount(X[mask1, j], minlength=256)
        pref0 = np.cumsum(hist0)
        pref1 = np.cumsum(hist1)
        total0 = pref0[-1]
        total1 = pref1[-1]
        for t in range(255):
            left0 = pref0[t]
            left1 = pref1[t]
            right0 = total0 - left0
            right1 = total1 - left1
            left_total = left0 + left1
            right_total = right0 + right1
            if left_total < min_samples_leaf or right_total < min_samples_leaf:
                continue
            gini_left = 1.0 - (left0/left_total)**2 - (left1/left_total)**2
            gini_right = 1.0 - (right0/right_total)**2 - (right1/right_total)**2
            weighted_gini = (left_total * gini_left + right_total * gini_right) / n
            if weighted_gini < best_gini:
                best_gini = weighted_gini
                best_feature = j
                best_threshold = t
    if best_feature == -1:
        return {"leaf": True, "class": int(np.argmax(counts))}
    left_mask = X[:, best_feature] <= best_threshold
    right_mask = ~left_mask
    left_tree = build_tree(X[left_mask], y[left_mask], depth+1, max_depth, min_samples_leaf)
    right_tree = build_tree(X[right_mask], y[right_mask], depth+1, max_depth, min_samples_leaf)
    return {"leaf": False, "feature": best_feature, "threshold": best_threshold,
            "left": left_tree, "right": right_tree}

def flatten_tree(node, nodes_list):
    idx = len(nodes_list)
    if node["leaf"]:
        nodes_list.append((255, 0, -1, -1, node["class"]))
    else:
        nodes_list.append((node["feature"], node["threshold"], -1, -1, 0))
        left_idx = flatten_tree(node["left"], nodes_list)
        right_idx = flatten_tree(node["right"], nodes_list)
        feature, threshold, _, _, cls = nodes_list[idx]
        nodes_list[idx] = (feature, threshold, left_idx, right_idx, cls)
    return idx

def evaluate(nodes, X, y):
    correct = 0
    for i in range(len(y)):
        node_idx = 0
        while True:
            feature, threshold, left, right, cls = nodes[node_idx]
            if feature == 255:
                if cls == y[i]:
                    correct += 1
                break
            if X[i, feature] <= threshold:
                node_idx = left
            else:
                node_idx = right
    return correct / len(y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    split_idx = int(0.8 * n)
    X_train, y_train = X[:split_idx], y[:split_idx]
    X_tune, y_tune = X[split_idx:], y[split_idx:]
    best_acc = -1.0
    best_params = None
    for max_depth in [5, 10, 15, 20, 25]:
        for min_samples_leaf in [1, 5, 10, 20]:
            tree = build_tree(X_train, y_train, 0, max_depth, min_samples_leaf)
            nodes = []
            flatten_tree(tree, nodes)
            acc = evaluate(nodes, X_tune, y_tune)
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_samples_leaf)
    max_depth, min_samples_leaf = best_params
    tree = build_tree(X, y, 0, max_depth, min_samples_leaf)
    nodes = []
    flatten_tree(tree, nodes)
    d = card["input"]["bytes"]
    out = struct.pack("<III", 0x54524531, d, len(nodes))
    for feature, threshold, left, right, cls in nodes:
        out += struct.pack("<BBiiB", feature, threshold, left, right, cls)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24;
    if (magic != 0x54524531) { fprintf(stderr, "bad weights: magic mismatch\n"); return 3; }
    uint32_t d = wb[4] | wb[5] << 8 | wb[6] << 16 | (uint32_t)wb[7] << 24;
    uint32_t num_nodes = wb[8] | wb[9] << 8 | wb[10] << 16 | (uint32_t)wb[11] << 24;
    if (nw != 12 + (long)num_nodes * 11) { fprintf(stderr, "bad weights: size mismatch\n"); return 3; }
    const unsigned char *p = wb + 12;
    uint8_t *feature = malloc(num_nodes);
    uint8_t *threshold = malloc(num_nodes);
    int32_t *left = malloc(num_nodes * sizeof(int32_t));
    int32_t *right = malloc(num_nodes * sizeof(int32_t));
    uint8_t *cls = malloc(num_nodes);
    for (uint32_t i = 0; i < num_nodes; i++) {
        feature[i] = p[0];
        threshold[i] = p[1];
        left[i] = (int32_t)(p[2] | p[3] << 8 | p[4] << 16 | (uint32_t)p[5] << 24);
        right[i] = (int32_t)(p[6] | p[7] << 8 | p[8] << 16 | (uint32_t)p[9] << 24);
        cls[i] = p[10];
        p += 11;
    }
    free(wb);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        uint32_t node_idx = 0;
        while (1) {
            if (feature[node_idx] == 255) {
                put_rec(stdout, &cls[node_idx], 1);
                break;
            }
            if (xi[feature[node_idx]] <= threshold[node_idx]) {
                node_idx = left[node_idx];
            } else {
                node_idx = right[node_idx];
            }
        }
    }
    return 0;
}
```