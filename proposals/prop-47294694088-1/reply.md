```hypothesis
Family: label-hashngram (hashed n-gram maximum entropy model).
Why: Kneser-Ney is a generative smoothed n-gram model; a discriminative linear model over hashed n-gram features (orders 1–6) directly optimizes next-char accuracy, shares statistical strength via hash collisions, and uses the full 16-byte context without sparsity issues.
Failure signal: dev accuracy ≤ 0.5157 (Kneser-Ney) or inference cost > 2× label-linear.
```
```python
import json, struct, sys
import numpy as np

MAX_ORDER = 6
D = 131072
SEED = 1
BATCH = 256
GRID_EPOCHS = 10
FINAL_EPOCHS = 20
LR_GRID = [0.03, 0.1, 0.3]
L2_GRID = [1e-5, 1e-4, 1e-3]

def fnv1a_32(data):
    h = 0x811c9dc5
    for b in data:
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def get_features(context, max_order, D):
    feats = []
    for L in range(1, max_order+1):
        if L <= len(context):
            ngram = context[-L:]
            h = fnv1a_32(ngram)
            feats.append(h & (D-1))
    return feats

def train_eval(lr, l2, epochs, idx, feat_array, y, C, D, F, rng):
    W = np.zeros((D, C), dtype=np.float32)
    n = len(idx)
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            batch_idx = idx[order[s:s+BATCH]]
            B = len(batch_idx)
            feats = feat_array[batch_idx].reshape(-1)
            W_gathered = W[feats]
            scores = W_gathered.reshape(B, F, C).sum(axis=1)
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            yy = y[batch_idx]
            probs[np.arange(B), yy] -= 1.0
            grad = probs / B
            grad_expanded = np.repeat(grad, F, axis=0)
            l2_grad = 2 * l2 * W_gathered
            total_grad = grad_expanded + l2_grad
            W[feats] -= lr * total_grad
    return W

def evaluate(W, idx, feat_array, y, C, F):
    feats = feat_array[idx].reshape(-1)
    scores = W[feats].reshape(len(idx), F, C).sum(axis=1)
    pred = scores.argmax(axis=1)
    return (pred == y[idx]).mean()

def main():
    card = json.load(open(sys.argv[1]))
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 16

    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    n = len(X_recs)
    assert len(y_recs) == n
    y = np.array([r[0] for r in y_recs], dtype=np.int64)

    all_feats = [get_features(rec, MAX_ORDER, D) for rec in X_recs]
    F = MAX_ORDER
    feat_array = np.array(all_feats, dtype=np.int32)

    split = n * 4 // 5
    train_idx = np.arange(split)
    tune_idx = np.arange(split, n)

    rng = np.random.default_rng(SEED)

    best_acc = -1
    best_lr = LR_GRID[0]
    best_l2 = L2_GRID[0]
    for lr in LR_GRID:
        for l2 in L2_GRID:
            W = train_eval(lr, l2, GRID_EPOCHS, train_idx, feat_array, y, C, D, F, rng)
            acc = evaluate(W, tune_idx, feat_array, y, C, F)
            print(f"lr={lr} l2={l2} tune_acc={acc:.4f}", file=sys.stderr)
            if acc > best_acc:
                best_acc = acc
                best_lr = lr
                best_l2 = l2

    print(f"Best: lr={best_lr} l2={best_l2} acc={best_acc:.4f}", file=sys.stderr)

    all_idx = np.arange(n)
    W_final = train_eval(best_lr, best_l2, FINAL_EPOCHS, all_idx, feat_array, y, C, D, F, rng)

    magic = 0x484E4731
    out = struct.pack("<4i", magic, d, D, C)
    out += W_final.astype("<f4").tobytes()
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
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static uint32_t fnv1a(const unsigned char *data, int len) {
    uint32_t h = 0x811c9dc5;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= 0x01000193;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x484E4731) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 16 || C != 65 || nw != 16 + 4L * D * C) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 4);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    const int MAX_ORDER = 6;
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = 0.0f;
        for (int L = 1; L <= MAX_ORDER; L++) {
            if (L <= d) {
                const unsigned char *ngram = xi + d - L;
                uint32_t h = fnv1a(ngram, L);
                int idx = h & (D - 1);
                const float *wrow = W + (long)idx * C;
                for (int c = 0; c < C; c++) scores[c] += wrow[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```