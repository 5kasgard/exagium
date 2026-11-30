```hypothesis
Family: label-dtree (single decision tree on raw byte features).
Why: The adult dataset has 14 byte-valued features (mix of ordinal and categorical). A depth-10 decision tree can capture non-linear interactions and threshold effects that linear models miss, while inference is just 10 integer comparisons per item – comparable to label-linear's cost. Training uses deterministic Gini splitting with histogram counting (no sorting), so it fits the time/memory budget.
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or inference cost exceeds ~1000 Ir/item, the model does not justify its complexity.
```

```python
"""label-dtree: single decision tree on raw byte features.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Exports a flat node array: magic 0x44545245, num_nodes, max_depth, n_features=14, n_classes=2;
then per node: int8 feature, uint8 threshold, int32 left, int32 right, uint8 is_leaf, float32 prob0, float32 prob1.
"""
import json, struct, sys
import numpy as np

SEED = 1
MAX_DEPTH = 10
MIN_SAMPLES = 20
MIN_GAIN = 1e-6

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini(counts):
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    return 1.0 - np.sum(p * p)

def best_split(X, y, indices):
    n = len(indices)
    if n < MIN_SAMPLES:
        return None, None, -1.0
    parent_counts = np.bincount(y[indices], minlength=2)
    parent_gini = gini(parent_counts)
    best_gain = -1.0
    best_feat = -1
    best_thresh = -1
    for feat in range(14):
        vals = X[indices, feat]
        # histogram per class
        hist0 = np.bincount(vals[y[indices] == 0], minlength=256)
        hist1 = np.bincount(vals[y[indices] == 1], minlength=256)
        # cumulative from left
        left0 = np.cumsum(hist0[:-1])
        left1 = np.cumsum(hist1[:-1])
        right0 = hist0.sum() - left0
        right1 = hist1.sum() - left1
        left_tot = left0 + left1
        right_tot = right0 + right1
        # avoid empty splits
        mask = (left_tot > 0) & (right_tot > 0)
        if not np.any(mask):
            continue
        left_gini = 1.0 - (left0/left_tot)**2 - (left1/left_tot)**2
        right_gini = 1.0 - (right0/right_tot)**2 - (right1/right_tot)**2
        weighted_gini = (left_tot * left_gini + right_tot * right_gini) / n
        gain = parent_gini - weighted_gini
        # tie-break: first feature, then lowest threshold
        idx = np.argmax(gain)
        if gain[idx] > best_gain + 1e-12:
            best_gain = gain[idx]
            best_feat = feat
            best_thresh = idx  # threshold is the value idx (split <= idx)
    if best_gain <= MIN_GAIN:
        return None, None, -1.0
    return best_feat, best_thresh, best_gain

def build_tree(X, y, indices, depth, nodes, node_idx):
    # returns node index
    counts = np.bincount(y[indices], minlength=2)
    prob = counts.astype(np.float32) / len(indices)
    if depth >= MAX_DEPTH or len(indices) < MIN_SAMPLES or counts[0] == 0 or counts[1] == 0:
        # leaf
        nodes.append((-1, 0, -1, -1, 1, prob[0], prob[1]))
        return len(nodes) - 1
    feat, thresh, gain = best_split(X, y, indices)
    if feat is None:
        nodes.append((-1, 0, -1, -1, 1, prob[0], prob[1]))
        return len(nodes) - 1
    left_mask = X[indices, feat] <= thresh
    left_idx = indices[left_mask]
    right_idx = indices[~left_mask]
    # create internal node placeholder
    cur_idx = len(nodes)
    nodes.append((feat, thresh, -1, -1, 0, 0.0, 0.0))
    left_child = build_tree(X, y, left_idx, depth + 1, nodes, cur_idx)
    right_child = build_tree(X, y, right_idx, depth + 1, nodes, cur_idx)
    # update children
    feat, thresh, _, _, is_leaf, p0, p1 = nodes[cur_idx]
    nodes[cur_idx] = (feat, thresh, left_child, right_child, is_leaf, p0, p1)
    return cur_idx

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    assert X.shape[1] == 14
    rng = np.random.default_rng(SEED)
    # shuffle indices for deterministic tie-breaking in bincount? Not needed, but we fix seed for any randomness.
    indices = np.arange(len(y))
    # no shuffle needed; tree building is deterministic given data order.
    nodes = []
    build_tree(X, y, indices, 0, nodes, 0)
    num_nodes = len(nodes)
    # serialize
    magic = 0x44545245  # 'ERTD'
    header = struct.pack("<Iiiii", magic, num_nodes, MAX_DEPTH, 14, 2)
    body = bytearray()
    for (feat, thresh, left, right, is_leaf, p0, p1) in nodes:
        body += struct.pack("<bBiiif", feat, thresh, left, right, is_leaf, p0, p1)
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-dtree inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes. Output record: 1 byte (class 0 or 1). */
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
    int8_t feat;
    uint8_t thresh;
    int32_t left;
    int32_t right;
    uint8_t is_leaf;
    float prob0;
    float prob1;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = *(uint32_t*)wb;
    if (magic != 0x44545245) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t num_nodes = *(int32_t*)(wb + 4);
    int32_t max_depth = *(int32_t*)(wb + 8);
    int32_t n_feat = *(int32_t*)(wb + 12);
    int32_t n_class = *(int32_t*)(wb + 16);
    if (n_feat != 14 || n_class != 2) { fprintf(stderr, "bad header\n"); return 3; }
    size_t node_size = sizeof(Node);
    if (nw != 20 + (long)num_nodes * node_size) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node*)(wb + 20);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 14) { fprintf(stderr, "item %ld is %u bytes, not 14\n", i, k); return 3; }
        int node_idx = 0;
        while (1) {
            Node *nd = &nodes[node_idx];
            if (nd->is_leaf) {
                unsigned char best = (nd->prob1 > nd->prob0) ? 1 : 0;
                put_rec(stdout, &best, 1);
                break;
            }
            uint8_t val = xi[nd->feat];
            if (val <= nd->thresh) node_idx = nd->left;
            else node_idx = nd->right;
        }
    }
    return 0;
}
```