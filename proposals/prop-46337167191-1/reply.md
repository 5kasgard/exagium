```hypothesis
Family: label-onehot (linear model on one-hot encoded pixel values 0-16).
Why: optdigits pixels are ordinal but only 17 distinct values; a linear model on z-scored values assumes monotonic effect, while one-hot captures arbitrary per-value contributions. This adds only 10x more parameters (10880 vs 640) but inference cost remains O(d*C) via lookup tables, matching label-linear's speed.
Failure indication: dev accuracy <= 0.9613 (label-linear) or inference cost exceeds label-linear by >10%.
```
```python
"""label-onehot: linear model on one-hot encoded pixel values (0..16).
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weight format: magic 0x4F4E4548, int32 d, V, C; float32 W[d][V][C], float32 b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 200
PATIENCE = 10

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    V = int(X.max()) + 1          # 17 for optdigits
    n = X.shape[0]

    # split: last 20% for validation (tuning split)
    n_val = n // 5
    n_train = n - n_val
    idx = np.arange(n)
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:], y[n_train:]

    rng = np.random.default_rng(SEED)
    W = rng.normal(0, 0.01, (d, V, C)).astype(np.float32)
    b = np.zeros(C, np.float32)

    # Adam state
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0

    def predict_scores(Xb):
        # Xb: (batch, d) uint8
        scores = np.tile(b, (Xb.shape[0], 1))
        for j in range(d):
            scores += W[j, Xb[:, j]]
        return scores

    def softmax_cross_entropy_grad(scores, yb):
        # scores: (batch, C), yb: (batch,)
        max_s = scores.max(axis=1, keepdims=True)
        exp_s = np.exp(scores - max_s)
        probs = exp_s / exp_s.sum(axis=1, keepdims=True)
        probs[np.arange(len(yb)), yb] -= 1.0
        return probs.astype(np.float32) / len(yb)

    best_val_acc = -1.0
    best_epoch = 0
    best_W, best_b = W.copy(), b.copy()

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx_batch = order[s:s+BATCH]
            Xb, yb = X_train[idx_batch], y_train[idx_batch]
            scores = predict_scores(Xb)
            grad = softmax_cross_entropy_grad(scores, yb)   # (batch, C)

            # gradients
            gW = np.zeros_like(W)
            gb = grad.sum(axis=0)
            for j in range(d):
                vals = Xb[:, j]
                for c in range(C):
                    np.add.at(gW[j, :, c], vals, grad[:, c])
            gW += L2 * W

            t += 1
            # Adam update
            for param, grad_param, m, v in [(W, gW, mW, vW), (b, gb, mb, vb)]:
                m *= 0.9; m += 0.1 * grad_param
                v *= 0.999; v += 0.001 * grad_param * grad_param
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation accuracy
        val_scores = predict_scores(X_val)
        val_pred = val_scores.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_W, best_b = W.copy(), b.copy()
        elif epoch - best_epoch >= PATIENCE:
            break

    # retrain on full data for best_epoch epochs
    W, b = rng.normal(0, 0.01, (d, V, C)).astype(np.float32), np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for epoch in range(best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s+BATCH]
            Xb, yb = X[idx_batch], y[idx_batch]
            scores = predict_scores(Xb)
            grad = softmax_cross_entropy_grad(scores, yb)

            gW = np.zeros_like(W)
            gb = grad.sum(axis=0)
            for j in range(d):
                vals = Xb[:, j]
                for c in range(C):
                    np.add.at(gW[j, :, c], vals, grad[:, c])
            gW += L2 * W

            t += 1
            for param, grad_param, m, v in [(W, gW, mW, vW), (b, gb, mb, vb)]:
                m *= 0.9; m += 0.1 * grad_param
                v *= 0.999; v += 0.001 * grad_param * grad_param
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x4F4E4548  # "ONEH"
    out = struct.pack("<4i", magic, d, V, C)
    out += best_W.astype("<f4").tobytes()
    out += best_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-onehot inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels 0..16). Output record: one byte class (0..9).
 * Weight format: magic 0x4F4E4548, int32 d, V, C; float32 W[d][V][C], float32 b[C]. */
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
    if (nw < 16 || hd[0] != 0x4F4E4548) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], V = hd[2], C = hd[3];
    if (C < 1 || C > 256 || V < 1 || V > 256 || d < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * d * V * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *W = (const float *)(hd + 4);
    const float *b = W + (long)d * V * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(scores, b, C * sizeof(float));
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            if (v >= V) { fprintf(stderr, "item %ld feature %d value %d >= V=%d\n", i, j, v, V); return 3; }
            const float *w = W + ((long)j * V + v) * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```