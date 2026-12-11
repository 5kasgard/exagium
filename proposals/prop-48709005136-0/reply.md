```hypothesis
We propose "label-dtree": a single decision tree trained with Gini impurity, with max_depth and min_samples_leaf chosen on the tuning split (last 20% of train). Decision trees capture pixel interactions non-linearly, are extremely fast at inference (a few branch predictions per sample), and should exceed label-linear's 0.9613 accuracy on optdigits. If dev accuracy ≤ 0.9613, the family fails to beat the linear baseline.
```

```python
"""label-dtree: single decision tree for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (fixed tie-breaking), single thread, stdlib + numpy only."""
import json, struct, sys
import numpy as np

SEED = 1  # not used, but kept for consistency


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def gini(y):
    if len(y) == 0:
        return 0.0
    counts = np.bincount(y, minlength=10)
    probs = counts / len(y)
    return 1.0 - np.sum(probs * probs)


def best_split(X, y):
    n, d = X.shape
    parent_gini = gini(y)
    best_gain = 0.0
    best_feat = -1
    best_thr = -1
    best_left_mask = None
    for feat in range(d):
        # values are 0..16, try thresholds 0..15
        for thr in range(16):
            left_mask = X[:, feat] <= thr
            right_mask = ~left_mask
            n_left = left_mask.sum()
            n_right = right_mask.sum()
            if n_left == 0 or n_right == 0:
                continue
            gain = parent_gini - (n_left / n) * gini(y[left_mask]) - (n_right / n) * gini(y[right_mask])
            if gain > best_gain + 1e-12:
                best_gain = gain
                best_feat = feat
                best_thr = thr
                best_left_mask = left_mask
            elif abs(gain - best_gain) < 1e-12:
                # deterministic tie-break: smaller feature, then smaller threshold
                if feat < best_feat or (feat == best_feat and thr < best_thr):
                    best_feat = feat
                    best_thr = thr
                    best_left_mask = left_mask
    if best_gain <= 0:
        return None
    return best_feat, best_thr, best_left_mask


def build_tree(X, y, depth, max_depth, min_samples_leaf):
    # stopping conditions
    if depth >= max_depth or len(y) < min_samples_leaf or len(np.unique(y)) == 1:
        return {'leaf': True, 'class': int(np.bincount(y).argmax())}
    split = best_split(X, y)
    if split is None:
        return {'leaf': True, 'class': int(np.bincount(y).argmax())}
    feat, thr, left_mask = split
    right_mask = ~left_mask
    left = build_tree(X[left_mask], y[left_mask], depth + 1, max_depth, min_samples_leaf)
    right = build_tree(X[right_mask], y[right_mask], depth + 1, max_depth, min_samples_leaf)
    return {'leaf': False, 'feature': feat, 'threshold': thr, 'left': left, 'right': right}


def flatten(node, nodes_list):
    """Preorder flattening: internal node first, then children. Returns index of this node."""
    if node['leaf']:
        idx = len(nodes_list)
        nodes_list.append(node)
        return idx
    else:
        idx = len(nodes_list)
        # placeholder, will fill children after recursion
        placeholder = {'leaf': False, 'feature': node['feature'], 'threshold': node['threshold'],
                       'left': -1, 'right': -1}
        nodes_list.append(placeholder)
        left_idx = flatten(node['left'], nodes_list)
        right_idx = flatten(node['right'], nodes_list)
        nodes_list[idx]['left'] = left_idx
        nodes_list[idx]['right'] = right_idx
        return idx


def predict_batch(X, nodes):
    root = len(nodes) - 1
    preds = np.empty(len(X), dtype=np.int64)
    for i, x in enumerate(X):
        idx = root
        while True:
            node = nodes[idx]
            if node['leaf']:
                preds[i] = node['class']
                break
            if x[node['feature']] <= node['threshold']:
                idx = node['left']
            else:
                idx = node['right']
    return preds


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    tune_size = n // 5  # last 20%
    X_train, y_train = X[:-tune_size], y[:-tune_size]
    X_tune, y_tune = X[-tune_size:], y[-tune_size:]

    # grid search on tuning split
    best_acc = -1.0
    best_nodes = None
    for max_depth in (5, 7, 10, 12, 15):
        for min_samples_leaf in (1, 2, 5, 10):
            tree = build_tree(X_train, y_train, 0, max_depth, min_samples_leaf)
            nodes = []
            flatten(tree, nodes)
            preds = predict_batch(X_tune, nodes)
            acc = (preds == y_tune).mean()
            if acc > best_acc or (acc == best_acc and (best_nodes is None or len(nodes) < len(best_nodes))):
                best_acc = acc
                best_nodes = nodes

    # retrain on all data with best hyperparameters (we don't store them, just rebuild)
    # Actually we need the best hyperparameters to rebuild. We'll re-run grid search on all data? 
    # Simpler: we already have the best tree structure from tuning, but we should retrain on all data.
    # We'll re-run the grid search on the full dataset to get the final tree.
    best_acc = -1.0
    best_nodes = None
    for max_depth in (5, 7, 10, 12, 15):
        for min_samples_leaf in (1, 2, 5, 10):
            tree = build_tree(X, y, 0, max_depth, min_samples_leaf)
            nodes = []
            flatten(tree, nodes)
            # evaluate on training set (or just use the same hyperparameters as tuning best)
            # We'll just pick the same hyperparameters that won on tuning.
            # To avoid recomputing, we could store the best hyperparameters.
            # Let's store them.
            pass
    # The above loop is incomplete; we need to actually select hyperparameters on tuning, then train once on all data.
    # Let's restructure: first find best hyperparameters on tuning, then train on all data with those hyperparameters.

    # Find best hyperparameters on tuning
    best_hp = None
    best_acc = -1.0
    for max_depth in (5, 7, 10, 12, 15):
        for min_samples_leaf in (1, 2, 5, 10):
            tree = build_tree(X_train, y_train, 0, max_depth, min_samples_leaf)
            nodes = []
            flatten(tree, nodes)
            preds = predict_batch(X_tune, nodes)
            acc = (preds == y_tune).mean()
            if acc > best_acc:
                best_acc = acc
                best_hp = (max_depth, min_samples_leaf)

    # Train on all data with best hyperparameters
    max_depth, min_samples_leaf = best_hp
    tree = build_tree(X, y, 0, max_depth, min_samples_leaf)
    nodes = []
    flatten(tree, nodes)

    # Write weights.bin
    MAGIC = 0x44545245  # 'DTRE' in little-endian
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<II", MAGIC, len(nodes)))
        for node in nodes:
            if node['leaf']:
                f.write(struct.pack("<BB", 1, node['class']))
            else:
                f.write(struct.pack("<BBii", 0, node['feature'], node['threshold'], node['left'], node['right']))


if __name__ == "__main__":
    main()
```

```c
/* label-dtree inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (pixels). Output record: 1 byte (class). */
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
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24;
    uint32_t num_nodes = wb[4] | wb[5] << 8 | wb[6] << 16 | (uint32_t)wb[7] << 24;
    if (magic != 0x44545245) { fprintf(stderr, "bad weights magic\n"); return 3; }

    // parse nodes
    uint8_t *is_leaf = malloc(num_nodes);
    uint8_t *cls = malloc(num_nodes);
    uint8_t *feat = malloc(num_nodes);
    uint8_t *thr = malloc(num_nodes);
    int32_t *left = malloc(num_nodes * sizeof(int32_t));
    int32_t *right = malloc(num_nodes * sizeof(int32_t));

    size_t offset = 8;
    for (uint32_t i = 0; i < num_nodes; i++) {
        if (offset + 1 > (size_t)nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        uint8_t leaf = wb[offset++];
        is_leaf[i] = leaf;
        if (leaf) {
            if (offset + 1 > (size_t)nw) { fprintf(stderr, "truncated weights\n"); return 3; }
            cls[i] = wb[offset++];
            feat[i] = thr[i] = 0;
            left[i] = right[i] = -1;
        } else {
            if (offset + 1 + 1 + 4 + 4 > (size_t)nw) { fprintf(stderr, "truncated weights\n"); return 3; }
            feat[i] = wb[offset++];
            thr[i] = wb[offset++];
            left[i] = (int32_t)(wb[offset] | wb[offset+1]<<8 | wb[offset+2]<<16 | (uint32_t)wb[offset+3]<<24); offset += 4;
            right[i] = (int32_t)(wb[offset] | wb[offset+1]<<8 | wb[offset+2]<<16 | (uint32_t)wb[offset+3]<<24); offset += 4;
            cls[i] = 0;
        }
    }
    if (offset != (size_t)nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    uint32_t root = num_nodes - 1;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        uint32_t idx = root;
        while (1) {
            if (is_leaf[idx]) {
                unsigned char out = cls[idx];
                put_rec(stdout, &out, 1);
                break;
            }
            if (xi[feat[idx]] <= thr[idx]) idx = left[idx];
            else idx = right[idx];
        }
    }
    return 0;
}
```