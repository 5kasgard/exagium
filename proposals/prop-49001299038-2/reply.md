```hypothesis
We propose a decision tree family "label-tree". Decision trees capture non-linear interactions and are extremely fast at inference (a few integer comparisons per sample). On tabular data like Adult, a single well-tuned tree often outperforms linear models. If dev accuracy does not exceed label-linear (0.8524), the hypothesis fails.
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

class DecisionTree:
    def __init__(self, max_depth=10, min_samples_leaf=1, rng=None):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.rng = rng if rng is not None else np.random.default_rng(SEED)
        self.nodes = []

    def gini(self, y):
        if len(y) == 0:
            return 0.0
        p1 = y.mean()
        p0 = 1 - p1
        return 1 - p0*p0 - p1*p1

    def best_split(self, X, y):
        n, d = X.shape
        best_gain = -1.0
        best_feature = -1
        best_threshold = 0
        parent_gini = self.gini(y)
        for f in range(d):
            order = np.argsort(X[:, f], kind='stable')
            Xf = X[order, f]
            y_sorted = y[order]
            left_0 = 0
            left_1 = 0
            right_0 = np.sum(y == 0)
            right_1 = np.sum(y == 1)
            i = 0
            while i < n:
                v = Xf[i]
                j = i
                while j < n and Xf[j] == v:
                    if y_sorted[j] == 0:
                        left_0 += 1
                        right_0 -= 1
                    else:
                        left_1 += 1
                        right_1 -= 1
                    j += 1
                left_total = left_0 + left_1
                right_total = right_0 + right_1
                if left_total >= self.min_samples_leaf and right_total >= self.min_samples_leaf:
                    gini_left = 1 - (left_0/left_total)**2 - (left_1/left_total)**2 if left_total > 0 else 0
                    gini_right = 1 - (right_0/right_total)**2 - (right_1/right_total)**2 if right_total > 0 else 0
                    gain = parent_gini - (left_total/n)*gini_left - (right_total/n)*gini_right
                    if gain > best_gain:
                        best_gain = gain
                        best_feature = f
                        best_threshold = v
                i = j
        return best_feature, best_threshold, best_gain

    def build(self, X, y, depth=0):
        node_idx = len(self.nodes)
        self.nodes.append(None)
        if depth >= self.max_depth or len(y) < 2 * self.min_samples_leaf or self.gini(y) == 0.0:
            leaf_class = 1 if np.sum(y) > len(y)/2 else 0
            self.nodes[node_idx] = (-1, 0, -1, -1, leaf_class)
            return node_idx
        feature, threshold, gain = self.best_split(X, y)
        if feature == -1 or gain <= 0:
            leaf_class = 1 if np.sum(y) > len(y)/2 else 0
            self.nodes[node_idx] = (-1, 0, -1, -1, leaf_class)
            return node_idx
        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask
        left_idx = self.build(X[left_mask], y[left_mask], depth+1)
        right_idx = self.build(X[right_mask], y[right_mask], depth+1)
        self.nodes[node_idx] = (feature, threshold, left_idx, right_idx, 0)
        return node_idx

    def fit(self, X, y):
        self.nodes = []
        self.build(X, y)
        return self

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    n = X.shape[0]
    split = int(0.8 * n)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    best_acc = -1.0
    best_params = {'max_depth': 5, 'min_samples_leaf': 1}
    for max_depth in [3,4,5,6,7,8,9,10]:
        for min_samples_leaf in [1,2,5,10,20]:
            rng = np.random.default_rng(SEED)
            tree = DecisionTree(max_depth=max_depth, min_samples_leaf=min_samples_leaf, rng=rng)
            tree.fit(X_train, y_train)
            # predict on validation
            preds = np.zeros(len(y_val), dtype=np.uint8)
            for i in range(len(y_val)):
                node_idx = 0
                while True:
                    feat, thresh, left, right, leaf = tree.nodes[node_idx]
                    if feat == -1:
                        preds[i] = leaf
                        break
                    if X_val[i, feat] <= thresh:
                        node_idx = left
                    else:
                        node_idx = right
            acc = np.mean(preds == y_val)
            if acc > best_acc:
                best_acc = acc
                best_params = {'max_depth': max_depth, 'min_samples_leaf': min_samples_leaf}
    print(f"Best params: {best_params}, val acc: {best_acc}", file=sys.stderr)

    rng = np.random.default_rng(SEED)
    final_tree = DecisionTree(max_depth=best_params['max_depth'], min_samples_leaf=best_params['min_samples_leaf'], rng=rng)
    final_tree.fit(X, y)

    magic = 0x54524545  # "TREE"
    nodes = final_tree.nodes
    num_nodes = len(nodes)
    header = struct.pack("<IIBBH", magic, num_nodes, d, best_params['max_depth'], best_params['min_samples_leaf'])
    out = bytearray(header)
    for node in nodes:
        feat, thresh, left, right, leaf = node
        out += struct.pack("<bBi i Bx", feat, thresh, left, right, leaf)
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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x54524545) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint32_t num_nodes = wb[4] | wb[5]<<8 | wb[6]<<16 | wb[7]<<24;
    uint8_t d = wb[8];
    uint8_t max_depth = wb[9];
    uint16_t min_samples_leaf = wb[10] | wb[11]<<8;
    if (nw != 12 + 12L * num_nodes) { fprintf(stderr, "bad weights size\n"); return 3; }
    if (d != 14) { fprintf(stderr, "unexpected feature count %d\n", d); return 3; }

    int8_t *feature = malloc(num_nodes);
    uint8_t *threshold = malloc(num_nodes);
    int32_t *left = malloc(num_nodes * sizeof(int32_t));
    int32_t *right = malloc(num_nodes * sizeof(int32_t));
    uint8_t *leaf_class = malloc(num_nodes);
    const unsigned char *node_ptr = wb + 12;
    for (uint32_t i = 0; i < num_nodes; i++) {
        feature[i] = (int8_t)node_ptr[0];
        threshold[i] = node_ptr[1];
        left[i] = (int32_t)(node_ptr[2] | node_ptr[3]<<8 | node_ptr[4]<<16 | node_ptr[5]<<24);
        right[i] = (int32_t)(node_ptr[6] | node_ptr[7]<<8 | node_ptr[8]<<16 | node_ptr[9]<<24);
        leaf_class[i] = node_ptr[10];
        node_ptr += 12;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        uint32_t node_idx = 0;
        while (1) {
            if (feature[node_idx] == -1) {
                unsigned char out = leaf_class[node_idx];
                put_rec(stdout, &out, 1);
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