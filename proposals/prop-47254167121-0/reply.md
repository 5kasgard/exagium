```hypothesis
Family: label-dtree (single deterministic decision tree)
Why: Optdigits has 64 low-cardinality ordinal features; a depth-limited CART with Gini splits captures non-linear boundaries better than linear models, while inference is a few dozen branches per item. Tuning max_depth and min_samples_leaf on the last 20% of train should yield >0.96 accuracy at << label-linear's 5058 Ir/item.
Failure: If dev accuracy ≤ 0.9613 or Ir/item ≥ 5000, the model does not improve on label-linear.
```

```python
import json, struct, sys
import numpy as np

SEED = 1
np.random.seed(SEED)

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def gini(y):
    if len(y) == 0:
        return 0.0
    counts = np.bincount(y, minlength=10)
    probs = counts / len(y)
    return 1.0 - np.sum(probs * probs)

class DecisionTree:
    def __init__(self, max_depth, min_samples_leaf, d, n_classes):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.d = d
        self.n_classes = n_classes
        self.nodes = []  # (feature, threshold, left, right, class)

    def build(self, X, y):
        self.nodes = []
        idx = np.arange(len(y), dtype=np.int32)
        self._build(idx, X, y, 0)
        return self

    def _build(self, idx, X, y, depth):
        n = len(idx)
        if n < self.min_samples_leaf or depth == self.max_depth:
            return self._make_leaf(y[idx])
        best_gini = 1.0
        best_feature = -1
        best_threshold = -1
        for f in range(self.d):
            vals = X[idx, f]
            for t in range(16):  # thresholds 0..15
                left_mask = vals <= t
                right_mask = ~left_mask
                n_left = left_mask.sum()
                n_right = right_mask.sum()
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue
                gini_left = gini(y[idx[left_mask]])
                gini_right = gini(y[idx[right_mask]])
                weighted_gini = (n_left * gini_left + n_right * gini_right) / n
                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_feature = f
                    best_threshold = t
        if best_feature == -1:
            return self._make_leaf(y[idx])
        left_mask = X[idx, best_feature] <= best_threshold
        right_mask = ~left_mask
        left_child = self._build(idx[left_mask], X, y, depth+1)
        right_child = self._build(idx[right_mask], X, y, depth+1)
        return self._make_internal(best_feature, best_threshold, left_child, right_child)

    def _make_leaf(self, y_leaf):
        counts = np.bincount(y_leaf, minlength=self.n_classes)
        cls = int(np.argmax(counts))
        node_idx = len(self.nodes)
        self.nodes.append((255, 0, -1, -1, cls))
        return node_idx

    def _make_internal(self, feature, threshold, left, right):
        node_idx = len(self.nodes)
        self.nodes.append((feature, threshold, left, right, 0))
        return node_idx

    def predict(self, X):
        n = X.shape[0]
        preds = np.zeros(n, dtype=np.uint8)
        for i in range(n):
            node = 0
            while True:
                feature, threshold, left, right, cls = self.nodes[node]
                if feature == 255:
                    preds[i] = cls
                    break
                if X[i, feature] > threshold:
                    node = right
                else:
                    node = left
        return preds

    def serialize(self):
        parts = [struct.pack("<III", 0x44545245, self.d, len(self.nodes))]
        for node in self.nodes:
            f, th, l, r, c = node
            parts.append(struct.pack("<BBiiB", f, th, l, r, c))
        return b''.join(parts)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    train_in = records(sys.argv[2])
    train_key = records(sys.argv[3])
    X = np.frombuffer(b"".join(train_in), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in train_key], dtype=np.uint8)
    n = len(y)
    tune_size = n // 5  # last 20%
    train_X, train_y = X[:-tune_size], y[:-tune_size]
    tune_X, tune_y = X[-tune_size:], y[-tune_size:]

    best_acc = -1.0
    best_params = (10, 5)  # default
    for max_depth in range(5, 16, 2):
        for min_samples_leaf in range(1, 11, 2):
            tree = DecisionTree(max_depth, min_samples_leaf, d, C).build(train_X, train_y)
            preds = tree.predict(tune_X)
            acc = np.mean(preds == tune_y)
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_samples_leaf)
    print(f"Best params: {best_params}, tune acc: {best_acc:.4f}", file=sys.stderr)

    final_tree = DecisionTree(*best_params, d, C).build(X, y)
    weights = final_tree.serialize()
    open(sys.argv[4], "wb").write(weights)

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
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hdr = (uint32_t *)w;
    if (hdr[0] != 0x44545245) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1];
    int num_nodes = hdr[2];
    if (nw != 12L + (long)num_nodes * 11) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *feature = malloc(num_nodes);
    unsigned char *threshold = malloc(num_nodes);
    int32_t *left = malloc(num_nodes * sizeof(int32_t));
    int32_t *right = malloc(num_nodes * sizeof(int32_t));
    unsigned char *cls = malloc(num_nodes);

    unsigned char *ptr = w + 12;
    for (int i = 0; i < num_nodes; i++) {
        feature[i] = ptr[0];
        threshold[i] = ptr[1];
        memcpy(&left[i], ptr + 2, 4);
        memcpy(&right[i], ptr + 6, 4);
        cls[i] = ptr[10];
        ptr += 11;
    }
    free(w);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int node = 0;
        while (feature[node] != 255) {
            if (xi[feature[node]] > threshold[node])
                node = right[node];
            else
                node = left[node];
        }
        unsigned char pred = cls[node];
        put_rec(stdout, &pred, 1);
    }
    if (x) free(x);
    free(feature); free(threshold); free(left); free(right); free(cls);
    return 0;
}
```