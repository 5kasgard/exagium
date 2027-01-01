```hypothesis
label-tree: a shallow decision tree (max depth 5) splitting on raw byte values. Anomalies are local deviations (spikes, shifts) that axis-aligned cuts can isolate. If dev accuracy does not beat label-linear by >0.5% or inference cost exceeds 2x, the family is not worthwhile.
```

```python
import json, struct, sys
import numpy as np

SEED = 1
VAL_FRACTION = 0.2
MAX_DEPTH_GRID = [3, 4, 5, 6]
MIN_LEAF_GRID = [1, 5, 10]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini(p):
    if p <= 0 or p >= 1:
        return 0.0
    return 1.0 - p * p - (1.0 - p) * (1.0 - p)

def find_best_split(X, y, idx):
    n = len(idx)
    if n == 0:
        return None, None, -1.0
    total_pos = y[idx].sum()
    parent_gini = gini(total_pos / n)
    best_gain = -1.0
    best_feat = 0
    best_thresh = 0
    for feat in range(64):
        vals = X[idx, feat]
        # histogram of class 1 per value
        cnt = np.bincount(vals, minlength=256)
        pos = np.bincount(vals, weights=y[idx], minlength=256)
        # cumulative from left
        cum_cnt = np.cumsum(cnt)
        cum_pos = np.cumsum(pos)
        # thresholds 0..254
        left_cnt = cum_cnt[:-1]
        right_cnt = n - left_cnt
        left_pos = cum_pos[:-1]
        right_pos = total_pos - left_pos
        mask = (left_cnt > 0) & (right_cnt > 0)
        if not mask.any():
            continue
        left_p = left_pos[mask] / left_cnt[mask]
        right_p = right_pos[mask] / right_cnt[mask]
        gain = parent_gini - (left_cnt[mask] / n) * gini(left_p) - (right_cnt[mask] / n) * gini(right_p)
        # first max (smallest threshold) due to argmax on flat array
        local_best = np.argmax(gain)
        if gain[local_best] > best_gain + 1e-12:
            best_gain = gain[local_best]
            best_feat = feat
            # thresholds are 0..254, mask indices correspond to thresholds where mask is True
            thresh_vals = np.where(mask)[0]
            best_thresh = thresh_vals[local_best]
    return best_feat, best_thresh, best_gain

def build_tree(X, y, idx, depth, max_depth, min_leaf, nodes):
    node_idx = len(nodes)
    nodes.append(None)  # placeholder
    n = len(idx)
    if n == 0:
        nodes[node_idx] = (1, 0, 0, 0, -1, -1, 0)
        return node_idx
    pos = y[idx].sum()
    # stopping criteria
    if depth >= max_depth or n < min_leaf or pos == 0 or pos == n:
        leaf_class = 1 if pos > n - pos else 0  # tie -> 0
        nodes[node_idx] = (1, 0, 0, 0, -1, -1, leaf_class)
        return node_idx
    feat, thresh, gain = find_best_split(X, y, idx)
    if gain <= 0:
        leaf_class = 1 if pos > n - pos else 0
        nodes[node_idx] = (1, 0, 0, 0, -1, -1, leaf_class)
        return node_idx
    left_mask = X[idx, feat] <= thresh
    left_idx = idx[left_mask]
    right_idx = idx[~left_mask]
    left_child = build_tree(X, y, left_idx, depth + 1, max_depth, min_leaf, nodes)
    right_child = build_tree(X, y, right_idx, depth + 1, max_depth, min_leaf, nodes)
    nodes[node_idx] = (0, feat, thresh, 0, left_child, right_child, 0)
    return node_idx

def evaluate(X, y, idx, nodes):
    correct = 0
    for i in idx:
        node = 0
        while True:
            is_leaf, feat, thresh, _, left, right, leaf_class = nodes[node]
            if is_leaf:
                if leaf_class == y[i]:
                    correct += 1
                break
            if X[i, feat] <= thresh:
                node = left
            else:
                node = right
    return correct / len(idx)

def write_weights(nodes, path):
    with open(path, "wb") as f:
        f.write(struct.pack("<II", 0x54524531, len(nodes)))
        for node in nodes:
            is_leaf, feat, thresh, _, left, right, leaf_class = node
            f.write(struct.pack("<BBBBiiB3x", is_leaf, feat, thresh, 0, left, right, leaf_class))

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    n = len(y)
    val_size = int(n * VAL_FRACTION)
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)

    best_acc = -1.0
    best_params = None
    best_nodes = None

    for max_depth in MAX_DEPTH_GRID:
        for min_leaf in MIN_LEAF_GRID:
            nodes = []
            build_tree(X, y, train_idx, 0, max_depth, min_leaf, nodes)
            acc = evaluate(X, y, val_idx, nodes)
            if acc > best_acc + 1e-12:
                best_acc = acc
                best_params = (max_depth, min_leaf)
                best_nodes = nodes

    # retrain on full data
    nodes = []
    build_tree(X, y, np.arange(n), 0, best_params[0], best_params[1], nodes)
    write_weights(nodes, sys.argv[4])

if __name__ == "__main__":
    main()
```

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint8_t is_leaf;
    uint8_t feature;
    uint8_t threshold;
    uint8_t pad;
    int32_t left;
    int32_t right;
    uint8_t leaf_class;
} Node;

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
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24;
    uint32_t num_nodes = wb[4] | wb[5] << 8 | wb[6] << 16 | (uint32_t)wb[7] << 24;
    if (magic != 0x54524531 || nw != 8 + (long)num_nodes * 16) { fprintf(stderr, "bad weights\n"); return 3; }
    Node *nodes = malloc(num_nodes * sizeof(Node));
    const unsigned char *p = wb + 8;
    for (uint32_t i = 0; i < num_nodes; i++) {
        nodes[i].is_leaf = p[0];
        nodes[i].feature = p[1];
        nodes[i].threshold = p[2];
        p += 4;
        nodes[i].left = p[0] | p[1] << 8 | p[2] << 16 | (int32_t)p[3] << 24;
        nodes[i].right = p[4] | p[5] << 8 | p[6] << 16 | (int32_t)p[7] << 24;
        p += 8;
        nodes[i].leaf_class = p[0];
        p += 4;
    }
    free(wb);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        int node = 0;
        while (1) {
            Node nd = nodes[node];
            if (nd.is_leaf) {
                out_byte = nd.leaf_class;
                break;
            }
            if (xi[nd.feature] <= nd.threshold) node = nd.left;
            else node = nd.right;
        }
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```