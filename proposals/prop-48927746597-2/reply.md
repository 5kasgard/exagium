```hypothesis
Family: label-dtree (single deterministic decision tree with histogram splits).
Why: Tabular data with mixed ordinal/categorical features benefits from non-linear splits; a shallow tree captures interactions cheaply. Histogram-based splitting on 256 bins per feature is fast and deterministic. Tuning max_depth on the held-out 20% avoids overfitting.
Failure mode: If best depth on tuning split is 1 (stump), accuracy matches label-linear; if deeper tree overfits, dev accuracy drops below 0.8524.
```

```python
import json, struct, sys
import numpy as np

SEED = 1

def records(path):
    data = open(path, "rb").read()
    out = []
    i = 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def gini_from_counts(counts):
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    return 1.0 - np.sum(p * p)

def build_tree(X, y, indices, depth, max_depth):
    n = len(indices)
    classes = y[indices]
    counts = np.bincount(classes, minlength=2)
    majority = int(np.argmax(counts))
    if depth == max_depth or n < 2 or counts[majority] == n:
        return {'leaf': True, 'class': majority}
    parent_gini = gini_from_counts(counts)
    best_gain = -1.0
    best_feature = -1
    best_threshold = -1
    for j in range(X.shape[1]):
        vals = X[indices, j]
        # histogram 256 x 2
        hist = np.zeros((256, 2), dtype=np.int32)
        np.add.at(hist, (vals, classes), 1)
        # cumulative left counts for thresholds 0..254
        left_counts = np.cumsum(hist[:-1], axis=0)          # (255,2)
        left_totals = left_counts.sum(axis=1)               # (255,)
        right_totals = n - left_totals
        valid = (left_totals > 0) & (right_totals > 0)
        if not np.any(valid):
            continue
        left_gini = 1.0 - np.sum((left_counts[valid] / left_totals[valid, None])**2, axis=1)
        right_counts = counts - left_counts[valid]
        right_gini = 1.0 - np.sum((right_counts / right_totals[valid, None])**2, axis=1)
        gains = parent_gini - (left_totals[valid]/n)*left_gini - (right_totals[valid]/n)*right_gini
        idx = int(np.argmax(gains))  # first max = smallest threshold
        gain = gains[idx]
        if gain > best_gain + 1e-12:
            best_gain = gain
            best_feature = j
            best_threshold = int(np.where(valid)[0][idx])
    if best_gain <= 0:
        return {'leaf': True, 'class': majority}
    left_mask = X[indices, best_feature] <= best_threshold
    left_indices = indices[left_mask]
    right_indices = indices[~left_mask]
    if len(left_indices) == 0 or len(right_indices) == 0:
        return {'leaf': True, 'class': majority}
    left_tree = build_tree(X, y, left_indices, depth+1, max_depth)
    right_tree = build_tree(X, y, right_indices, depth+1, max_depth)
    return {'leaf': False, 'feature': best_feature, 'threshold': best_threshold,
            'left': left_tree, 'right': right_tree}

def flatten_tree(tree):
    nodes = []
    def rec(node):
        if node['leaf']:
            idx = len(nodes)
            nodes.append((1, 255, 255, -1, -1, node['class']))
            return idx
        else:
            idx = len(nodes)
            nodes.append((0, node['feature'], node['threshold'], -1, -1, 255))
            left_idx = rec(node['left'])
            right_idx = rec(node['right'])
            nodes[idx] = (0, node['feature'], node['threshold'], left_idx, right_idx, 255)
            return idx
    rec(tree)
    return nodes

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    n = X.shape[0]
    split = int(n * 0.8)
    train_idx = np.arange(split)
    val_idx = np.arange(split, n)
    best_depth = 1
    best_acc = 0.0
    for depth in range(1, 16):
        tree = build_tree(X, y, train_idx, 0, depth)
        nodes = flatten_tree(tree)
        correct = 0
        for i in val_idx:
            node_idx = 0
            while True:
                is_leaf, feat, thresh, left, right, cls = nodes[node_idx]
                if is_leaf:
                    pred = cls
                    break
                if X[i, feat] <= thresh:
                    node_idx = left
                else:
                    node_idx = right
            if pred == y[i]:
                correct += 1
        acc = correct / len(val_idx)
        if acc > best_acc:
            best_acc = acc
            best_depth = depth
    tree = build_tree(X, y, np.arange(n), 0, best_depth)
    nodes = flatten_tree(tree)
    magic = 0x44545245  # "DTREE" in little-endian ASCII
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<IIII", magic, len(nodes), X.shape[1], best_depth))
        for node in nodes:
            is_leaf, feat, thresh, left, right, cls = node
            f.write(struct.pack("<BBBiiiB", is_leaf, feat, thresh, left, right, cls))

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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wbuf[0] | (wbuf[1]<<8) | (wbuf[2]<<16) | ((uint32_t)wbuf[3]<<24);
    if (magic != 0x44545245) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint32_t num_nodes = wbuf[4] | (wbuf[5]<<8) | (wbuf[6]<<16) | ((uint32_t)wbuf[7]<<24);
    uint32_t d = wbuf[8] | (wbuf[9]<<8) | (wbuf[10]<<16) | ((uint32_t)wbuf[11]<<24);
    uint32_t max_depth = wbuf[12] | (wbuf[13]<<8) | (wbuf[14]<<16) | ((uint32_t)wbuf[15]<<24);
    long expected = 16 + (long)num_nodes * 16;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *is_leaf = malloc(num_nodes);
    unsigned char *feature = malloc(num_nodes);
    unsigned char *threshold = malloc(num_nodes);
    int32_t *left = malloc(num_nodes * sizeof(int32_t));
    int32_t *right = malloc(num_nodes * sizeof(int32_t));
    unsigned char *leaf_class = malloc(num_nodes);
    unsigned char *p = wbuf + 16;
    for (uint32_t i = 0; i < num_nodes; i++) {
        is_leaf[i] = p[0];
        feature[i] = p[1];
        threshold[i] = p[2];
        left[i] = p[3] | (p[4]<<8) | (p[5]<<16) | ((int32_t)p[6]<<24);
        right[i] = p[7] | (p[8]<<8) | (p[9]<<16) | ((int32_t)p[10]<<24);
        leaf_class[i] = p[11];
        p += 16;
    }
    free(wbuf);
    unsigned char *xbuf = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(xbuf, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        uint32_t node = 0;
        while (1) {
            if (is_leaf[node]) {
                put_rec(stdout, &leaf_class[node], 1);
                break;
            }
            unsigned char val = xi[feature[node]];
            if (val <= threshold[node])
                node = left[node];
            else
                node = right[node];
        }
    }
    return 0;
}
```