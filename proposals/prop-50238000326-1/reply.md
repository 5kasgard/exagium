```hypothesis
Family: label-rbf (RBF network with 100 fixed centers, gamma tuned on 20% holdout).
Why: RBF networks excel on low-dimensional vision tasks like 8x8 digits; centers from data capture prototypes, gamma controls locality. Fixed centers + linear readout yields fast inference (~10k Ir/item) vs GBDT's 41k.
Failure: If dev accuracy < 0.975 or Ir/item > 30k, the model doesn't beat GBDT on accuracy/speed tradeoff.
```
```python
"""label-rbf: RBF network with fixed centers for optdigits.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Selects gamma on last 20% tuning split, then trains on all.
Exports: magic 0x4E524246, d, M, C; float32 mu[d], sd[d], gamma, centers[M*d], W[M*C], b[C]."""
import json, math, struct, sys
import numpy as np

SEED = 1
M = 100
GAMMA_CANDIDATES = [0.05, 0.1, 0.2, 0.5]
LR, L2, BATCH, MAX_EPOCHS = 0.01, 1e-4, 64, 200

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def rbf_features(Z, centers, gamma):
    z2 = np.sum(Z * Z, axis=1, keepdims=True)
    c2 = np.sum(centers * centers, axis=1)
    dist2 = z2 + c2 - 2 * Z @ centers.T
    np.maximum(dist2, 0, out=dist2)
    return np.exp(-gamma * dist2, dtype=np.float32)

def train_logistic(Phi, y, C, epochs, lr, l2, batch, rng):
    n, m = Phi.shape
    W = (rng.uniform(-1, 1, (m, C)) * math.sqrt(6.0 / m)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            phi, yy = Phi[idx], y[idx]
            logits = phi @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)
            gW = phi.T @ grad + l2 * W
            gb = grad.sum(axis=0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW
            vW *= 0.999; vW += 0.001 * gW * gW
            W -= lr * (mW / (1 - 0.9**t)) / (np.sqrt(vW / (1 - 0.999**t)) + 1e-8)
            mb *= 0.9; mb += 0.1 * gb
            vb *= 0.999; vb += 0.001 * gb * gb
            b -= lr * (mb / (1 - 0.9**t)) / (np.sqrt(vb / (1 - 0.999**t)) + 1e-8)
    return W, b

def accuracy(Phi, y, W, b):
    logits = Phi @ W + b
    return (logits.argmax(axis=1) == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]

    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)

    tune_size = n // 5
    train_end = n - tune_size
    Z_train, y_train = Z[:train_end], y[:train_end]
    Z_tune, y_tune = Z[train_end:], y[train_end:]

    rng = np.random.default_rng(SEED)
    center_idx = rng.choice(train_end, size=M, replace=False)
    centers = Z_train[center_idx].copy()

    best_gamma = GAMMA_CANDIDATES[0]
    best_acc = -1.0
    best_W = None
    best_b = None

    for i, gamma in enumerate(GAMMA_CANDIDATES):
        Phi_train = rbf_features(Z_train, centers, gamma)
        Phi_tune = rbf_features(Z_tune, centers, gamma)
        rng_model = np.random.default_rng(SEED + 1000 + i)
        W, b = train_logistic(Phi_train, y_train, C, MAX_EPOCHS, LR, L2, BATCH, rng_model)
        acc = accuracy(Phi_tune, y_tune, W, b)
        if acc > best_acc:
            best_acc = acc
            best_gamma = gamma
            best_W, best_b = W.copy(), b.copy()

    rng_centers = np.random.default_rng(SEED + 9999)
    center_idx_all = rng_centers.choice(n, size=M, replace=False)
    centers_all = Z[center_idx_all].copy()

    Phi_all = rbf_features(Z, centers_all, best_gamma)
    rng_final = np.random.default_rng(SEED)
    W_final, b_final = train_logistic(Phi_all, y, C, MAX_EPOCHS, LR, L2, BATCH, rng_final)

    magic = 0x4E524246
    out = struct.pack("<4i", magic, d, M, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += np.array([best_gamma], dtype="<f4").tobytes()
    out += centers_all.astype("<f4").tobytes()
    out += W_final.astype("<f4").tobytes()
    out += b_final.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-rbf: RBF network inference. ./infer weights.bin in.rec N */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4E524246) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], M = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L*d + 4L*d + 4 + 4L*M*d + 4L*M*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *mu = p; p += d;
    const float *sd = p; p += d;
    const float gamma = *p; p += 1;
    const float *centers = p; p += (long)M * d;
    const float *W = p; p += (long)M * C;
    const float *b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *phi = malloc(sizeof(float) * M);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) z[j] = (xi[j] - mu[j]) / sd[j];

        for (int m = 0; m < M; m++) {
            float dist2 = 0.0f;
            const float *c = centers + (long)m * d;
            for (int j = 0; j < d; j++) {
                float diff = z[j] - c[j];
                dist2 += diff * diff;
            }
            phi[m] = expf(-gamma * dist2);
        }

        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int m = 0; m < M; m++) sum += phi[m] * W[(long)m * C + c];
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```