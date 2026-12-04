```hypothesis
Factorization Machine (FM) with class-specific factors (K=4) captures pairwise feature interactions
while retaining linear-time inference via lookup tables. The adult task has mixed ordinal/categorical
features where interactions (e.g., education × occupation) are known to help. An FM adds only
d·256·C·K parameters (≈28k for d=14, C=2, K=4) and computes interactions in O(d·K) per item.
If dev accuracy does not exceed label-linear (0.8524) by ≥0.5 pp, the extra cost is not justified.
```

```python
"""label-fm: Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib + numpy only.
Encodes each feature as 256-value lookup tables for linear weights and per-class factors.
Trains with Adam on cross-entropy, tunes K on last 20% of train.in, then retrains on all data.
Weights format: magic(0x464D3100), d, K, C, L[d,256,C], V[d,256,C,K] (all float32 little-endian)."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
CANDIDATE_K = [2, 4, 8]  # tuning grid for number of factors
MAGIC = 0x464D3100  # "FM1\0"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_fm(X, y, K, epochs, rng, lr=LR, l2=L2, batch=BATCH):
    """Train FM on given data for given epochs, return L, V."""
    n, d = X.shape
    C = 2
    # Initialize L (d, 256, C) and V (d, 256, C, K)
    scale = math.sqrt(6.0 / (256 * K))
    L = rng.uniform(-scale, scale, (d, 256, C)).astype(np.float32)
    V = rng.uniform(-scale, scale, (d, 256, C, K)).astype(np.float32)
    # Adam state
    mL, vL = np.zeros_like(L), np.zeros_like(L)
    mV, vV = np.zeros_like(V), np.zeros_like(V)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)
            # Forward
            lin = np.zeros((bsz, C), np.float32)
            sumV = np.zeros((bsz, C, K), np.float32)
            sumV2 = np.zeros((bsz, C, K), np.float32)
            for j in range(d):
                v = xb[:, j]
                lin += L[j, v]
                sumV += V[j, v]
                sumV2 += V[j, v] ** 2
            inter = 0.5 * np.sum(sumV ** 2 - sumV2, axis=2)
            scores = lin + inter
            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            probs /= bsz  # (bsz, C)
            # Gradients
            gradL = np.zeros_like(L)
            gradV = np.zeros_like(V)
            for j in range(d):
                v = xb[:, j]
                np.add.at(gradL[j], v, probs)
                # interaction gradient: for each class c, factor f: dL/dV = probs_c * (sumV_cf - V_jvcf)
                for c in range(C):
                    for f in range(K):
                        g = probs[:, c] * (sumV[:, c, f] - V[j, v, c, f])
                        np.add.at(gradV[j, :, c, f], v, g)
            # L2 regularization
            gradL += l2 * L
            gradV += l2 * V
            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            mL = beta1 * mL + (1 - beta1) * gradL
            vL = beta2 * vL + (1 - beta2) * gradL ** 2
            mL_hat = mL / (1 - beta1 ** t)
            vL_hat = vL / (1 - beta2 ** t)
            L -= lr * mL_hat / (np.sqrt(vL_hat) + eps)

            mV = beta1 * mV + (1 - beta1) * gradV
            vV = beta2 * vV + (1 - beta2) * gradV ** 2
            mV_hat = mV / (1 - beta1 ** t)
            vV_hat = vV / (1 - beta2 ** t)
            V -= lr * mV_hat / (np.sqrt(vV_hat) + eps)
    return L, V

def eval_fm(X, y, L, V):
    n = X.shape[0]
    d = X.shape[1]
    C, K = L.shape[2], V.shape[3]
    correct = 0
    for i in range(n):
        lin = np.zeros(C, np.float32)
        sumV = np.zeros((C, K), np.float32)
        sumV2 = np.zeros((C, K), np.float32)
        for j in range(d):
            v = X[i, j]
            lin += L[j, v]
            sumV += V[j, v]
            sumV2 += V[j, v] ** 2
        inter = 0.5 * np.sum(sumV ** 2 - sumV2, axis=1)
        scores = lin + inter
        pred = np.argmax(scores)
        if pred == y[i]:
            correct += 1
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    # Split: last 20% for tuning
    val_size = n // 5
    train_X, val_X = X[:-val_size], X[-val_size:]
    train_y, val_y = y[:-val_size], y[-val_size:]

    rng = np.random.default_rng(SEED)
    best_K = CANDIDATE_K[0]
    best_acc = -1.0
    # Quick tuning: train each K for a few epochs
    tune_epochs = min(10, math.ceil(100000 / len(train_X)))
    for K in CANDIDATE_K:
        L, V = train_fm(train_X, train_y, K, tune_epochs, rng)
        acc = eval_fm(val_X, val_y, L, V)
        if acc > best_acc:
            best_acc = acc
            best_K = K

    # Retrain on all data with best_K
    final_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    L, V = train_fm(X, y, best_K, final_epochs, rng)

    # Write weights
    out = struct.pack("<4i", MAGIC, d, best_K, C)
    out += L.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class index per record.
 * Weights: magic(0x464D3100), d, K, C, L[d,256,C], V[d,256,C,K] (float32 LE). */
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
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L
        + 4L * d * 256 * C
        + 4L * d * 256 * C * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *L = (const float *)(hd + 4);
    const float *V = L + (long)d * 256 * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *lin = malloc(sizeof(float) * C);
    float *sumV = malloc(sizeof(float) * C * K);
    float *sumV2 = malloc(sizeof(float) * C * K);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) {
            lin[c] = 0.0f;
            for (int f = 0; f < K; f++) {
                sumV[c * K + f] = 0.0f;
                sumV2[c * K + f] = 0.0f;
            }
        }
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *Lj = L + ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) lin[c] += Lj[c];
            const float *Vj = V + (((long)j * 256 + v) * C + 0) * K;
            for (int c = 0; c < C; c++) {
                for (int f = 0; f < K; f++) {
                    float val = Vj[c * K + f];
                    sumV[c * K + f] += val;
                    sumV2[c * K + f] += val * val;
                }
            }
        }
        float best_score = -1e30f;
        unsigned char best = 0;
        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int f = 0; f < K; f++) {
                float s = sumV[c * K + f];
                inter += 0.5f * (s * s - sumV2[c * K + f]);
            }
            float score = lin[c] + inter;
            if (score > best_score) {
                best_score = score;
                best = (unsigned char)c;
            }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```