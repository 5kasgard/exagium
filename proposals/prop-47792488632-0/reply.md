```hypothesis
Family: label-dtree (single deterministic decision tree with tuned max depth).
Why: Optdigits pixels have local spatial correlations; axis-aligned splits can capture simple stroke patterns (e.g., "pixel (3,4) > 8") that linear models miss. A shallow tree (depth ≤15) gives non-linear decision boundaries with very fast inference (a few branch predictions per sample).
Failure: If dev accuracy ≤ 0.9613 (label-linear) or inference cost > 2× label-linear, the family is not worthwhile.
```

```python
import json, struct, sys
import numpy as np

SEED = 1
MIN_SAMPLES_LEAF = 10
MAX_DEPTH_CANDIDATES = [5, 7, 10, 12, 15]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def entropy(counts):
    total = counts.sum()
    if total == 0:
        return 0.0
    probs = counts / total
    return -np.sum(probs[probs > 0] * np.log2(probs[probs > 0]))

def information_gain(parent_counts, left_counts, right_counts):
    total = parent_counts.sum()
    if total == 0:
        return 0.0
    left_total = left_counts.sum()
    right_total = right_counts.sum()
    if left_total == 0 or right_total == 0:
        return 0.0
    h_parent = entropy(parent_counts)
    h_left = entropy(left_counts)
    h_right = entropy(right_counts)
    return h_parent - (left_total/total)*h_left - (right_total/total)*h_right

def build_tree(X, y, depth, max_depth, num_classes):
    n_samples = X.shape[0]
    counts = np.bincount(y, minlength=num_classes)
    majority_class = np.argmax(counts)
    if depth >= max_depth or n_samples < MIN_SAMPLES_LEAF or np.max(counts) == n_samples:
        return {'leaf': True, 'class': majority_class, 'counts': counts}
    best_gain = -1.0
    best_feature = -1
    best_threshold = -1
    best_left_idx = None
    best_right_idx = None
    for feat in range(X.shape[1]):
        for thr in range(1, 17):
            mask = X[:, feat] <= thr
            left_idx = np.where(mask)[0]
            right_idx = np.where(~mask)[0]
            if len(left_idx) == 0 or len(right_idx) == 0:
                continue
            left_counts = np.bincount(y[left_idx], minlength=num_classes)
            right_counts = np.bincount(y[right_idx], minlength=num_classes)
            gain = information_gain(counts, left_counts, right_counts)
            if gain > best_gain + 1e-12:
                best_gain = gain
                best_feature = feat
                best_threshold = thr
                best_left_idx = left_idx
                best_right_idx = right_idx
    if best_gain <= 0:
        return {'leaf': True, 'class': majority_class, 'counts': counts}
    left_tree = build_tree(X[best_left_idx], y[best_left_idx], depth+1, max_depth, num_classes)
    right_tree = build_tree(X[best_right_idx], y[best_right_idx], depth+1, max_depth, num_classes)
    return {'leaf': False, 'feature': best_feature, 'threshold': best_threshold,
            'left': left_tree, 'right': right_tree, 'counts': counts}

def flatten_tree(node, nodes_list):
    idx = len(nodes_list)
    if node['leaf']:
        nodes_list.append({
            'feature': 0, 'threshold': 0, 'leaf_class': node['class'],
            'is_leaf': 1, 'left': -1, 'right': -1
        })
    else:
        nodes_list.append({
            'feature': node['feature'], 'threshold': node['threshold'],
            'leaf_class': 0, 'is_leaf': 0, 'left': -1, 'right': -1
        })
        left_idx = flatten_tree(node['left'], nodes_list)
        right_idx = flatten_tree(node['right'], nodes_list)
        nodes_list[idx]['left'] = left_idx
        nodes_list[idx]['right'] = right_idx
    return idx

def evaluate_tree(nodes, X):
    n = X.shape[0]
    preds = np.zeros(n, dtype=np.uint8)
    for i in range(n):
        xi = X[i]
        node_idx = 0
        while True:
            node = nodes[node_idx]
            if node['is_leaf']:
                preds[i] = node['leaf_class']
                break
            if xi[node['feature']] <= node['threshold']:
                node_idx = node['left']
            else:
                node_idx = node['right']
    return preds

def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    num_classes = card["classes"]
    d = X.shape[1]
    n = X.shape[0]
    tune_size = int(0.2 * n)
    train_X, tune_X = X[:-tune_size], X[-tune_size:]
    train_y, tune_y = y[:-tune_size], y[-tune_size:]
    
    best_depth = MAX_DEPTH_CANDIDATES[0]
    best_acc = -1.0
    for depth in MAX_DEPTH_CANDIDATES:
        tree = build_tree(train_X, train_y, 0, depth, num_classes)
        nodes = []
        flatten_tree(tree, nodes)
        preds = evaluate_tree(nodes, tune_X)
        acc = accuracy(tune_y, preds)
        if acc > best_acc + 1e-12:
            best_acc = acc
            best_depth = depth
    tree = build_tree(X, y, 0, best_depth, num_classes)
    nodes = []
    flatten_tree(tree, nodes)
    
    magic = 0x44545245
    num_nodes = len(nodes)
    header = struct.pack("<5I", magic, num_nodes, num_classes, d, best_depth)
    node_bytes = bytearray()
    for node in nodes:
        node_bytes += struct.pack("<BBBBii4x", node['feature'], node['threshold'],
                                  node['leaf_class'], node['is_leaf'], node['left'], node['right'])
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(node_bytes)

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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)wbuf;
    uint32_t magic = hd[0];
    uint32_t num_nodes = hd[1];
    uint32_t num_classes = hd[2];
    uint32_t d = hd[3];
    uint32_t max_depth = hd[4];
    if (magic != 0x44545245) { fprintf(stderr, "bad weights: magic mismatch\n"); return 3; }
    if (num_classes != 10) { fprintf(stderr, "bad weights: classes != 10\n"); return 3; }
    size_t expected = 20 + (size_t)num_nodes * 16;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: expected %zu, got %ld\n", expected, nw); return 3; }
    unsigned char *nodes = wbuf + 20;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        int node_idx = 0;
        while (1) {
            unsigned char *node = nodes + node_idx * 16;
            uint8_t feature = node[0];
            uint8_t threshold = node[1];
            uint8_t leaf_class = node[2];
            uint8_t is_leaf = node[3];
            int32_t left = *(int32_t*)(node + 4);
            int32_t right = *(int32_t*)(node + 8);
            if (is_leaf) {
                out_byte = leaf_class;
                break;
            }
            if (xi[feature] <= threshold) {
                node_idx = left;
            } else {
                node_idx = right;
            }
        }
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```