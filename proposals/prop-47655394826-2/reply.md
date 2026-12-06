```hypothesis
Factorization Machine (FM) with binary logistic loss: learns pairwise feature interactions via low-rank embeddings (K=8). 
Should beat label-linear on Adult because categorical features (8 of 14) have strong interactions (e.g., education×occupation). 
Inference is O(d·K) with tiny tables (~130 KB), so CPU cost stays near linear. 
If dev accuracy ≤ 0.8524 or Ir/item > 1000, the model does not justify its complexity.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
K_CHOICES = [4, 8, 16]  # tuning grid
MAGIC = 0x464D3132  # "FM12"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def train_fm(X, y, K, epochs, rng, verbose=False):
    n, d = X.shape
    # parameters
    bias = 0.0
    L = np.zeros((d, 256), np.float32)          # linear weights
    E = np.zeros((d, 256, K), np.float32)       # embeddings
    # Xavier init for embeddings
    scale = math.sqrt(6.0 / (1 + K))
    E[:] = rng.uniform(-scale, scale, E.shape).astype(np.float32)

    # Adam state
    mb, mL, mE = 0.0, np.zeros_like(L), np.zeros_like(E)
    vb, vL, vE = 0.0, np.zeros_like(L), np.zeros_like(E)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (b, d) uint8
            yb = y[idx]          # (b,) int64
            b = len(idx)

            # gather parameters for this batch
            Lb = L[np.arange(d), xb.T].T                     # (b, d)
            Eb = E[np.arange(d), xb.T].transpose(1,0,2)      # (b, d, K)

            linear_sum = Lb.sum(axis=1)                      # (b,)
            sum_k = Eb.sum(axis=1)                           # (b, K)
            sum_sq_k = (Eb * Eb).sum(axis=1)                 # (b, K)
            inter = 0.5 * ((sum_k * sum_k - sum_sq_k).sum(axis=1))  # (b,)

            score = bias + linear_sum + inter                # (b,)
            p = sigmoid(score)
            g = (p - yb).astype(np.float32)                  # (b,)

            # gradients
            db = g.mean()
            dL_batch = g[:, None]                            # (b, d)
            # dE_batch = g[:, None, None] * (sum_k[:, None, :] - Eb)  # (b, d, K)
            dE_batch = g[:, None, None] * (sum_k[:, None, :] - Eb)

            # accumulate with L2
            t += 1
            # bias
            mb = beta1 * mb + (1 - beta1) * (db + L2 * bias)
            vb = beta2 * vb + (1 - beta2) * (db + L2 * bias) ** 2
            bias -= LR * (mb / (1 - beta1 ** t)) / (math.sqrt(vb / (1 - beta2 ** t)) + eps)

            # linear table
            gL = dL_batch.T                                  # (d, b)
            # add.at into mL, vL
            rows = np.arange(d)[:, None]                     # (d, 1)
            cols = xb.T                                      # (d, b)
            np.add.at(mL, (rows, cols), (1 - beta1) * (gL + L2 * L[rows, cols]))
            np.add.at(vL, (rows, cols), (1 - beta2) * (gL + L2 * L[rows, cols]) ** 2)
            mL *= beta1; vL *= beta2
            L -= LR * (mL / (1 - beta1 ** t)) / (np.sqrt(vL / (1 - beta2 ** t)) + eps)

            # embedding table
            gE = dE_batch.transpose(1, 0, 2)                 # (d, b, K)
            np.add.at(mE, (rows[:, :, None], cols[:, :, None], np.arange(K)[None, None, :]),
                      (1 - beta1) * (gE + L2 * E[rows[:, :, None], cols[:, :, None], np.arange(K)[None, None, :]]))
            np.add.at(vE, (rows[:, :, None], cols[:, :, None], np.arange(K)[None, None, :]),
                      (1 - beta2) * (gE + L2 * E[rows[:, :, None], cols[:, :, None], np.arange(K)[None, None, :]]) ** 2)
            mE *= beta1; vE *= beta2
            E -= LR * (mE / (1 - beta1 ** t)) / (np.sqrt(vE / (1 - beta2 ** t)) + eps)

    return bias, L, E

def eval_fm(X, y, bias, L, E):
    n, d = X.shape
    K = E.shape[2]
    Lb = L[np.arange(d), X.T].T
    Eb = E[np.arange(d), X.T].transpose(1,0,2)
    linear_sum = Lb.sum(axis=1)
    sum_k = Eb.sum(axis=1)
    sum_sq_k = (Eb * Eb).sum(axis=1)
    inter = 0.5 * ((sum_k * sum_k - sum_sq_k).sum(axis=1))
    score = bias + linear_sum + inter
    pred = (score > 0).astype(np.int64)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    assert d == 14

    # split: last 20% for tuning
    split = int(0.8 * n)
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_K, best_acc = 8, -1.0
    for K in K_CHOICES:
        # quick training on 80% for tuning
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_tr)))
        bias, L, E = train_fm(X_tr, y_tr, K, epochs, rng)
        acc = eval_fm(X_va, y_va, bias, L, E)
        if acc > best_acc:
            best_acc, best_K = acc, K

    # retrain on full data with best_K
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    bias, L, E = train_fm(X, y, best_K, epochs, rng)

    # write weights.bin
    # header: magic, d, K, C(=2), bias
    # then linear table [d][256] (float32)
    # then embedding table [d][256][K] (float32)
    out = struct.pack("<5i", MAGIC, d, best_K, 2, 0)  # placeholder for bias as int? bias is float.
    # We'll pack bias as float after the 5 ints? Let's do: 4 ints (magic, d, K, C) then float bias.
    # Re-pack correctly:
    out = struct.pack("<4i", MAGIC, d, best_K, 2)
    out += struct.pack("<f", bias)
    out += L.astype("<f4").tobytes()
    out += E.astype("<f4").tobytes()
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }

    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x464D3132) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], K = hdr[2], C = hdr[3];
    if (d != 14 || K <= 0 || K > 32 || C != 2) { fprintf(stderr, "bad header\n"); return 3; }

    float *ptr = (float *)(hdr + 4);
    float bias = *ptr++;
    size_t L_size = (size_t)d * 256;
    size_t E_size = (size_t)d * 256 * K;
    long expected = 20 + 4 * (1 + L_size + E_size);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *L = ptr; ptr += L_size;
    float *E = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_k = (float *)malloc(sizeof(float) * K);
    float *sum_sq_k = (float *)malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = bias;
        memset(sum_k, 0, sizeof(float) * K);
        memset(sum_sq_k, 0, sizeof(float) * K);

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            score += L[(size_t)j * 256 + v];
            const float *emb = &E[((size_t)j * 256 + v) * K];
            for (int f = 0; f < K; f++) {
                float e = emb[f];
                sum_k[f] += e;
                sum_sq_k[f] += e * e;
            }
        }
        for (int f = 0; f < K; f++) {
            score += 0.5f * (sum_k[f] * sum_k[f] - sum_sq_k[f]);
        }
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```