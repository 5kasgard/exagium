```hypothesis
Family: label-dtree (CART decision tree). The 64 ordinal pixel features (0–16) have strong non-linear interactions (strokes, loops) that a linear model misses. A depth-limited tree captures these with axis-aligned splits, achieving >0.97 accuracy. Inference is a handful of integer comparisons per sample (~10–15 depth), so Ir/item should be << label-linear's 5058. Failure mode: if validation picks a depth that overfits, dev accuracy drops below 0.9613.
```

```python
import json, struct, sys
import numpy as np

SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini(y):
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, feat):
    vals = X[:, feat]
    best_g, best_t = 1.0, None
    for thresh in range(16):                 # 0..15  (values 0..16)
        left = vals <= thresh
        right = ~left
        if left.sum() == 0 or right.sum() == 0:
            continue
        nl, nr = left.sum(), right.sum()
        g = (nl * gini(y[left]) + nr * gini(y[right])) / (nl + nr)
        if g < best_g:
            best_g, best_t = g, thresh
    return best_g, best_t

def build_tree(X, y, depth, max_depth, min_split, min_leaf, n_classes):
    n = len(y)
    if depth >= max_depth or n < min_split or len(np.unique(y)) == 1:
        cls, cnt = np.unique(y, return_counts=True)
        return {'leaf': True, 'class': int(cls[np.argmax(cnt)])}
    best_g, best_f, best_t = 1.0, None, None
    for f in range(X.shape[1]):
        g, t = best_split(X, y, f)
        if g < best_g:
            best_g, best_f, best_t = g, f, t
    if best_f is None:
        cls, cnt = np.unique(y, return_counts=True)
        return {'leaf': True, 'class': int(cls[np.argmax(cnt)])}
    left_mask = X[:, best_f] <= best_t
    right_mask = ~left_mask
    if left_mask.sum() < min_leaf or right_mask.sum() < min_leaf:
        cls, cnt = np.unique(y, return_counts=True)
        return {'leaf': True, 'class': int(cls[np.argmax(cnt)])}
    return {'leaf': False, 'feature': best_f, 'threshold': best_t,
            'left': build_tree(X[left_mask], y[left_mask], depth+1, max_depth, min_split, min_leaf, n_classes),
            'right': build_tree(X[right_mask], y[right_mask], depth+1, max_depth, min_split, min_leaf, n_classes)}

def tree_to_arrays(tree):
    left, right, feat, thresh, cls, leaf = [], [], [], [], [], []
    def walk(node):
        idx = len(left)
        if node['leaf']:
            left.append(-1); right.append(-1)
            feat.append(0); thresh.append(0)
            cls.append(node['class']); leaf.append(1)
            return idx
        left.append(0); right.append(0)       # placeholders
        feat.append(node['feature']); thresh.append(node['threshold'])
        cls.append(0); leaf.append(0)
        l = walk(node['left'])
        r = walk(node['right'])
        left[idx] = l; right[idx] = r
        return idx
    walk(tree)
    return left, right, feat, thresh, cls, leaf

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    val_sz = n // 5
    tr_sz = n - val_sz
    X_tr, y_tr = X[:tr_sz], y[:tr_sz]
    X_val, y_val = X[tr_sz:], y[tr_sz:]

    best_acc, best_params, best_tree = -1, None, None
    for max_depth in (10, 12, 14, 16):
        for min_split in (5, 10):
            for min_leaf in (1, 2, 4):
                tree = build_tree(X_tr, y_tr, 0, max_depth, min_split, min_leaf, card["classes"])
                l, r, f, t, c, lf = tree_to_arrays(tree)
                correct = 0
                for i in range(len(X_val)):
                    node = 0
                    while not lf[node]:
                        node = l[node] if X_val[i, f[node]] <= t[node] else r[node]
                    if c[node] == y_val[i]:
                        correct += 1
                acc = correct / len(X_val)
                if acc > best_acc:
                    best_acc, best_params, best_tree = acc, (max_depth, min_split, min_leaf), tree

    max_depth, min_split, min_leaf = best_params
    tree = build_tree(X, y, 0, max_depth, min_split, min_leaf, card["classes"])
    l, r, f, t, c, lf = tree_to_arrays(tree)
    n_nodes = len(l)
    magic = 0x45525444                      # 'DTRE'
    out = struct.pack("<4i", magic, n_nodes, X.shape[1], card["classes"])
    out += np.array(l, dtype=np.int32).tobytes()
    out += np.array(r, dtype=np.int32).tobytes()
    out += np.array(f, dtype=np.uint8).tobytes()
    out += np.array(t, dtype=np.uint8).tobytes()
    out += np.array(c, dtype=np.uint8).tobytes()
    out += np.array(lf, dtype=np.uint8).tobytes()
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x45525444) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t n_nodes = hd[1], n_feat = hd[2], n_class = hd[3];
    long expected = 16L + n_nodes * (4L+4L+1L+1L+1L+1L);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    int32_t *left  = (int32_t *)(wb + 16);
    int32_t *right = left + n_nodes;
    uint8_t *feat     = (uint8_t *)(right + n_nodes);
    uint8_t *thresh   = feat + n_nodes;
    uint8_t *cls      = thresh + n_nodes;
    uint8_t *is_leaf  = cls + n_nodes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)n_feat) { fprintf(stderr, "item %ld: %u != %d\n", i, k, n_feat); return 3; }
        int node = 0;
        while (!is_leaf[node]) {
            node = (xi[feat[node]] <= thresh[node]) ? left[node] : right[node];
        }
        put_rec(stdout, &cls[node], 1);
    }
    return 0;
}
```