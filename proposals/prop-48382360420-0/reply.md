```hypothesis
Family: label-poly2 (degree-2 polynomial features + linear classifier).  
Why: Optdigits pixels have strong pairwise interactions (strokes, loops); a convex model on all monomials up to degree 2 captures these without the non‑convexity of an MLP. The same Adam optimiser as label‑linear is used, with L2 chosen on the tuning split.  
Failure signal: If dev accuracy does not exceed label‑linear (0.9613) by at least 0.005, the added inference cost (≈30× more multiply‑adds) is not justified.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def expand(X):
    """X: (n, d) standardized float32. Returns (n, 1 + d + d*(d+1)//2) float32."""
    n, d = X.shape
    nfeat = 1 + d + d * (d + 1) // 2
    Phi = np.empty((n, nfeat), dtype=np.float32)
    Phi[:, 0] = 1.0
    Phi[:, 1:1 + d] = X
    idx = 1 + d
    for i in range(d):
        for j in range(i, d):
            Phi[:, idx] = X[:, i] * X[:, j]
            idx += 1
    return Phi


def train_logreg(Phi, y, C, L2, epochs, rng):
    n, nfeat = Phi.shape
    W = np.zeros((nfeat, C), np.float32)
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            phi, yy = Phi[idx], y[idx]
            logits = phi @ W
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (phi.T @ probs) / len(yy) + L2 * W
            t += 1
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad * grad
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            W -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape

    # Standardize (ordinal)
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    X_std = ((X - mu) / sd).astype(np.float32)

    # Tuning split: last 20% in file order
    n_tune = n // 5
    train_idx = np.arange(n - n_tune)
    tune_idx = np.arange(n - n_tune, n)
    X_tr, y_tr = X_std[train_idx], y[train_idx]
    X_tu, y_tu = X_std[tune_idx], y[tune_idx]

    Phi_tr = expand(X_tr)
    Phi_tu = expand(X_tu)

    rng = np.random.default_rng(SEED)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(train_idx)))

    best_acc = -1.0
    best_L2 = L2_GRID[0]
    best_W = None
    for L2 in L2_GRID:
        W = train_logreg(Phi_tr, y_tr, C, L2, epochs, rng)
        logits = Phi_tu @ W
        pred = logits.argmax(axis=1)
        acc = (pred == y_tu).mean()
        if acc > best_acc:
            best_acc = acc
            best_L2 = L2
            best_W = W.copy()

    # Retrain on full data
    Phi_full = expand(X_std)
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W_final = train_logreg(Phi_full, y, C, best_L2, epochs_full, rng)

    nfeat = Phi_full.shape[1]
    # Weights file: magic, d, nfeat, C; mu[d], sd[d]; W[nfeat, C] (row-major float32)
    magic = 0x504F4C32  # "POL2"
    out = struct.pack("<4i", magic, d, nfeat, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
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
#include <math.h>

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
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1];
    int nfeat = hd[2];
    int C = hd[3];
    if (d != 64 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L*d + 4L*d + 4L*nfeat*C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *mu = (float *)(wb + 16);
    float *sd = mu + d;
    float *W = sd + d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * nfeat);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        feat[0] = 1.0f;
        for (int j = 0; j < d; j++) {
            feat[1 + j] = (xi[j] - mu[j]) / sd[j];
        }
        int idx = 1 + d;
        for (int i1 = 0; i1 < d; i1++) {
            float vi = feat[1 + i1];
            for (int i2 = i1; i2 < d; i2++) {
                feat[idx++] = vi * feat[1 + i2];
            }
        }
        for (int c = 0; c < C; c++) scores[c] = 0.0f;
        for (int f = 0; f < nfeat; f++) {
            float wf = feat[f];
            if (wf == 0.0f) continue;
            const float *wrow = W + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += wf * wrow[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```