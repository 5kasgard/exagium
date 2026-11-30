```hypothesis
Factorization Machines capture pairwise feature interactions with low-rank embeddings, which suits the Adult dataset where interactions like (education, occupation) or (marital-status, sex) are predictive. A binary FM with latent dim k=8 adds only ~32K parameters vs linear's ~3K, keeping inference fast. If dev accuracy doesn't exceed label-linear's 0.8524, the interactions are either uninformative or require higher rank than the tuning split allows.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000
LR_GRID = [1e-3, 3e-3]
K_GRID = [4, 8, 16]
L2 = 1e-4

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def fm_forward(X, bias, w, V):
    # X: (n, d) uint8
    n, d = X.shape
    k = V.shape[2]
    linear = bias + np.sum(w[np.arange(d), X], axis=1).astype(np.float32)
    # interaction: 0.5 * sum_f ( (sum_j V[j, x_j, f])^2 - sum_j V[j, x_j, f]^2 )
    Vx = V[np.arange(d), X]          # (n, d, k)
    sum_Vx = Vx.sum(axis=1)          # (n, k)
    sum_sq = (Vx * Vx).sum(axis=1)   # (n, k)
    inter = 0.5 * ((sum_Vx * sum_Vx - sum_sq).sum(axis=1)).astype(np.float32)
    return linear + inter

def loss_grad(logit, y):
    # binary cross-entropy with logits, y in {0,1}
    z = np.clip(logit, -30, 30)
    p = 1.0 / (1.0 + np.exp(-z))
    g = p - y                        # dL/dlogit
    return g.astype(np.float32)

def train_fm(X, y, k, lr, epochs, rng):
    n, d = X.shape
    bias = np.float32(0.0)
    w = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)
    # Adam state
    mb, mw, mV = 0.0, np.zeros_like(w), np.zeros_like(V)
    vb, vw, vV = 0.0, np.zeros_like(w), np.zeros_like(V)
    b1, b2 = 0.9, 0.999
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xi, yi = X[idx], y[idx]
            logit = fm_forward(xi, bias, w, V)
            g = loss_grad(logit, yi)[:, None]  # (B,1)
            t += 1
            # bias
            gb = g.mean()
            mb = b1*mb + (1-b1)*gb
            vb = b2*vb + (1-b2)*gb*gb
            bias -= lr * (mb/(1-b1**t)) / (np.sqrt(vb/(1-b2**t)) + 1e-8)
            # w
            gw = np.zeros_like(w)
            np.add.at(gw, (np.arange(d)[:,None], xi.T), g.T / BATCH)
            gw += L2 * w
            mw = b1*mw + (1-b1)*gw
            vw = b2*vw + (1-b2)*gw*gw
            w -= lr * (mw/(1-b1**t)) / (np.sqrt(vw/(1-b2**t)) + 1e-8)
            # V
            Vx = V[np.arange(d), xi]           # (B, d, k)
            sum_Vx = Vx.sum(axis=1, keepdims=True)  # (B, 1, k)
            gV = g[:,:,None] * (sum_Vx - Vx) / BATCH  # (B, d, k)
            gV = gV.sum(axis=0) + L2 * V
            mV = b1*mV + (1-b1)*gV
            vV = b2*vV + (1-b2)*gV*gV
            V -= lr * (mV/(1-b1**t)) / (np.sqrt(vV/(1-b2**t)) + 1e-8)
    return bias, w, V

def accuracy(X, y, bias, w, V):
    logit = fm_forward(X, bias, w, V)
    pred = (logit > 0).astype(np.int64)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    assert d == 14
    rng = np.random.default_rng(SEED)
    # tuning split: last 20%
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]
    best_acc, best_k, best_lr = -1, 8, 3e-3
    for k in K_GRID:
        for lr in LR_GRID:
            epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_tr)))
            bias, w, V = train_fm(X_tr, y_tr, k, lr, epochs, rng)
            acc = accuracy(X_va, y_va, bias, w, V)
            if acc > best_acc:
                best_acc, best_k, best_lr = acc, k, lr
    # final train on all data
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    bias, w, V = train_fm(X, y, best_k, best_lr, epochs, rng)
    # write weights: magic, d, k, C=2, bias, w[d][256], V[d][256][k]
    magic = 0x464D4C31  # 'FML1'
    out = struct.pack("<4i", magic, d, best_k, 2)
    out += struct.pack("<f", bias)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d != 14 || C != 2 || k <= 0 || k > 32) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L*d*256*(1L + k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 5); // after 5 int32
    float bias = *p++; p += d*256; // skip w, we don't need linear term? Wait we do.
    // Actually layout: bias, w[d][256], V[d][256][k]
    const float *w = (const float *)(hd + 5) + 1; // after bias
    const float *V = w + d*256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sumV = malloc(sizeof(float) * k);
    float *sumSq = malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float logit = bias;
        for (int f = 0; f < k; f++) sumV[f] = sumSq[f] = 0.0f;
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            logit += w[j*256 + v];
            const float *Vrow = V + (j*256 + v)*k;
            for (int f = 0; f < k; f++) {
                float val = Vrow[f];
                sumV[f] += val;
                sumSq[f] += val*val;
            }
        }
        for (int f = 0; f < k; f++) logit += 0.5f * (sumV[f]*sumV[f] - sumSq[f]);
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sumV); free(sumSq);
    return 0;
}
```