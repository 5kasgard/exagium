```hypothesis
Family: label-fm (Factorization Machine). Adult's mixed categorical/ordinal features benefit from pairwise interactions; a low-rank FM (K=8) captures these with O(d·K) inference, beating linear while staying fast. Failure if dev accuracy ≤ 0.8524 or Ir/item > 2× label-linear.
```
```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (can be tuned on the last 20% of train.in)
SEED = 1
K_CHOICES = [4, 8, 16]          # factor dimensions to try
LR = 1e-2
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 30
SAMPLES = 600000

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def train_fm(X, y, d, K, lr, l2, batch, max_epochs, rng):
    n = X.shape[0]
    # Table: [d, 256, 1+K]  (linear weight + factor vector)
    T = rng.uniform(-0.01, 0.01, (d, 256, 1 + K)).astype(np.float32)
    w0 = np.float32(0.0)
    # Adam state
    m_T = np.zeros_like(T); v_T = np.zeros_like(T)
    m_w0 = np.float32(0.0); v_w0 = np.float32(0.0)
    t = 0
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            bsz = xb.shape[0]
            # Gather embeddings
            # T[xb] -> (b, d, 1+K)
            emb = T[np.arange(d), xb.T].transpose(1, 0, 2)  # (b, d, 1+K)
            lin = emb[:, :, 0].sum(axis=1) + w0             # (b,)
            fac = emb[:, :, 1:]                             # (b, d, K)
            fac_sum = fac.sum(axis=1)                       # (b, K)
            fac_sq_sum = (fac * fac).sum(axis=1)            # (b, K)
            inter = 0.5 * ((fac_sum * fac_sum - fac_sq_sum).sum(axis=1))  # (b,)
            score = lin + inter
            prob = sigmoid(score)
            # Gradient of BCE w.r.t score
            dL = (prob - yb).astype(np.float32)             # (b,)
            # Gradients
            # w0
            gw0 = dL.mean()
            # Linear weights: for each feature j, value v, gradient = dL (broadcast)
            gT_lin = np.zeros((d, 256), np.float32)
            # Factor gradients: dL * (fac_sum_k - F_{j,k})
            gT_fac = np.zeros((d, 256, K), np.float32)
            for j in range(d):
                vals = xb[:, j]
                # Linear part
                np.add.at(gT_lin[j], vals, dL)
                # Factor part
                # fac_sum shape (b, K), fac[:, j, :] shape (b, K)
                diff = fac_sum - fac[:, j, :]               # (b, K)
                # dL[:, None] * diff  -> (b, K)
                grad_fac = dL[:, None] * diff
                np.add.at(gT_fac[j], vals, grad_fac)
            # Average over batch
            gT_lin /= bsz
            gT_fac /= bsz
            # Combine into full gradient for T
            gT = np.zeros_like(T)
            gT[:, :, 0] = gT_lin
            gT[:, :, 1:] = gT_fac
            # L2 regularization
            gT += l2 * T
            gw0 += l2 * w0
            # Adam update
            t += 1
            # T
            m_T = 0.9 * m_T + 0.1 * gT
            v_T = 0.999 * v_T + 0.001 * gT * gT
            m_hat = m_T / (1 - 0.9 ** t)
            v_hat = v_T / (1 - 0.999 ** t)
            T -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            # w0
            m_w0 = 0.9 * m_w0 + 0.1 * gw0
            v_w0 = 0.999 * v_w0 + 0.001 * gw0 * gw0
            m_hat_w0 = m_w0 / (1 - 0.9 ** t)
            v_hat_w0 = v_w0 / (1 - 0.999 ** t)
            w0 -= lr * m_hat_w0 / (np.sqrt(v_hat_w0) + 1e-8)
    return T, w0

def evaluate(X, y, T, w0, K):
    n = X.shape[0]
    d = X.shape[1]
    emb = T[np.arange(d), X.T].transpose(1, 0, 2)
    lin = emb[:, :, 0].sum(axis=1) + w0
    fac = emb[:, :, 1:]
    fac_sum = fac.sum(axis=1)
    fac_sq_sum = (fac * fac).sum(axis=1)
    inter = 0.5 * ((fac_sum * fac_sum - fac_sq_sum).sum(axis=1))
    score = lin + inter
    pred = (score > 0).astype(np.int64)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)

    # Split for tuning: last 20% in file order
    n = X.shape[0]
    split = int(0.8 * n)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    best_K = K_CHOICES[0]
    best_acc = -1.0
    for K in K_CHOICES:
        T, w0 = train_fm(X_train, y_train, d, K, LR, L2, BATCH, MAX_EPOCHS, rng)
        acc = evaluate(X_val, y_val, T, w0, K)
        if acc > best_acc:
            best_acc = acc
            best_K = K

    # Retrain on all data with best K
    T, w0 = train_fm(X, y, d, best_K, LR, L2, BATCH, MAX_EPOCHS, rng)

    # Write weights file
    # Magic: 0x464D3130 ("FM10")
    # int32: d, K, C
    # float32: w0
    # float32: table[d][256][1+K] (row-major)
    magic = 0x464D3130
    header = struct.pack("<4i", magic, d, best_K, C)
    w0_bytes = struct.pack("<f", w0)
    table_bytes = T.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + w0_bytes + table_bytes)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (0 or 1). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D3130) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d <= 0 || K <= 0 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 * (1 + K);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(wb + 16);
    float w0 = *p++;
    const float (*table)[256][1 + K] = (const float (*)[256][1 + K])p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *fac_sum = calloc(K, sizeof(float));
    float *fac_sq_sum = calloc(K, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float lin = w0;
        memset(fac_sum, 0, K * sizeof(float));
        memset(fac_sq_sum, 0, K * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *row = table[j][xi[j]];
            lin += row[0];
            for (int f = 0; f < K; f++) {
                float v = row[1 + f];
                fac_sum[f] += v;
                fac_sq_sum[f] += v * v;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < K; f++) {
            float s = fac_sum[f];
            inter += 0.5f * (s * s - fac_sq_sum[f]);
        }
        float score = lin + inter;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```