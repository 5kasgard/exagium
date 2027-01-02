```hypothesis
A Generalized Additive Model (GAM) treats each of the 14 pre-binned features independently with a per-value lookup table for each class, summing contributions for the final logits. This captures non-linear per-feature effects (unlike label-linear which z-scores ordinal bins) while remaining extremely fast and parameter-efficient (~7K params). The existing "gam" family reached 0.8641 accuracy at 447 Ir/item, nearly matching label-gbdt (0.8664) at 17x lower cost. This implementation uses deterministic Adam on the full additive logistic loss with tuning-split hyperparameter selection, expecting ≥0.865 accuracy at <500 Ir/item. Failure would be accuracy <0.860 or cost >1000 Ir/item.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.1
L2 = 1e-4
BATCH = 256
EPOCHS = 50
TUNE_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n_all = len(y_all)
    n_tune = int(n_all * TUNE_FRAC)
    n_train = n_all - n_tune
    
    X_tr, X_tune = X_all[:n_train], X_all[n_train:]
    y_tr, y_tune = y_all[:n_train], y_all[n_train:]
    
    rng = np.random.default_rng(SEED)
    
    # Initialize tables: [d, 256, C] and bias [C]
    tables = np.zeros((d, 256, C), dtype=np.float32)
    bias = np.zeros(C, dtype=np.float32)
    
    # Adam state
    mt = np.zeros_like(tables)
    vt = np.zeros_like(tables)
    mb = np.zeros_like(bias)
    vb = np.zeros_like(bias)
    t = 0
    
    def forward(X):
        n = len(X)
        scores = np.tile(bias, (n, 1))
        for j in range(d):
            scores += tables[j, X[:, j]]
        return scores
    
    def loss_acc(scores, y):
        scores = scores - scores.max(axis=1, keepdims=True)
        exp_scores = np.exp(scores)
        probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
        log_probs = np.log(probs + 1e-12)
        nll = -log_probs[np.arange(len(y)), y].mean()
        reg = 0.5 * L2 * (tables * tables).sum() + 0.5 * L2 * (bias * bias).sum()
        acc = (scores.argmax(axis=1) == y).mean()
        return nll + reg, acc
    
    def backward(X, y, probs):
        n = len(y)
        grad = probs.copy()
        grad[np.arange(n), y] -= 1.0
        grad /= n
        g_tables = np.zeros_like(tables)
        g_bias = grad.sum(axis=0)
        for j in range(d):
            np.add.at(g_tables[j], X[:, j], grad)
        g_tables += L2 * tables
        g_bias += L2 * bias
        return g_tables, g_bias
    
    best_tables, best_bias = tables.copy(), bias.copy()
    best_acc = -1.0
    
    for epoch in range(EPOCHS):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            scores = forward(Xb)
            scores = scores - scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            g_tables, g_bias = backward(Xb, yb, probs)
            t += 1
            mt = 0.9 * mt + 0.1 * g_tables
            vt = 0.999 * vt + 0.001 * g_tables * g_tables
            mh = mt / (1 - 0.9 ** t)
            vh = vt / (1 - 0.999 ** t)
            tables -= LR * mh / (np.sqrt(vh) + 1e-8)
            mb = 0.9 * mb + 0.1 * g_bias
            vb = 0.999 * vb + 0.001 * g_bias * g_bias
            mbh = mb / (1 - 0.9 ** t)
            vbh = vb / (1 - 0.999 ** t)
            bias -= LR * mbh / (np.sqrt(vbh) + 1e-8)
        
        # Tune eval
        scores_tune = forward(X_tune)
        _, acc_tune = loss_acc(scores_tune, y_tune)
        if acc_tune > best_acc:
            best_acc = acc_tune
            best_tables, best_bias = tables.copy(), bias.copy()
    
    # Retrain on all data with best init (few epochs)
    tables, bias = best_tables, best_bias
    mt = np.zeros_like(tables); vt = np.zeros_like(tables)
    mb = np.zeros_like(bias); vb = np.zeros_like(bias)
    t = 0
    for epoch in range(10):
        order = rng.permutation(n_all)
        for s in range(0, n_all, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_all[idx], y_all[idx]
            scores = forward(Xb)
            scores = scores - scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            g_tables, g_bias = backward(Xb, yb, probs)
            t += 1
            mt = 0.9 * mt + 0.1 * g_tables
            vt = 0.999 * vt + 0.001 * g_tables * g_tables
            mh = mt / (1 - 0.9 ** t)
            vh = vt / (1 - 0.999 ** t)
            tables -= LR * mh / (np.sqrt(vh) + 1e-8)
            mb = 0.9 * mb + 0.1 * g_bias
            vb = 0.999 * vb + 0.001 * g_bias * g_bias
            mbh = mb / (1 - 0.9 ** t)
            vbh = vb / (1 - 0.999 ** t)
            bias -= LR * mbh / (np.sqrt(vbh) + 1e-8)
    
    # Write weights: magic, d, C, bias[C], tables[d][256][C]
    out = struct.pack("<3i", 0x47414D31, d, C)
    out += bias.astype("<f4").tobytes()
    out += tables.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x47414D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 12 + 4L * C + 4L * d * 256 * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *bias = (const float *)(hd + 3);
    const float *tables = bias + C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(scores, bias, C * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *t = tables + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += t[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```