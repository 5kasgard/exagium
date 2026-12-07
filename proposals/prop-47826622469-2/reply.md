```hypothesis
Family: label-fm (Factorization Machine degree-2 with low-rank embeddings).
Why: The adult task has 14 byte-wide features (ordinal quantile bins + categorical indices). A linear model misses pairwise interactions; a full FM captures them with O(d*K) parameters (K=4). Training with Adam on logistic loss is fast and deterministic. The model should beat label-linear (0.8524) by modeling interactions while staying far cheaper than label-gbdt (7570 Ir/item).
Failure signal: If dev accuracy ≤ 0.8524 or inference cost > 2000 Ir/item, the family does not justify its complexity.
```

```python
"""label-fm: Factorization Machine (degree 2) for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Encodes each of the d=14 features as 256 categories (0..255). Learns:
  bias (scalar), linear weights W[d,256], embeddings V[d,256,K] (K tuned on last 20% of train.in).
Exports binary: magic(0x464D3231), d, K, C, bias, W[d*256], V[d*256*K] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
CANDIDATE_K = [2, 4, 8]          # tried on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(y_true, y_pred):
    return (y_true == y_pred).mean()


def train_fm(X, y, K, epochs, rng):
    n, d = X.shape
    C = 2
    # parameters
    bias = np.float32(0.0)
    W = rng.uniform(-0.01, 0.01, (d, 256)).astype(np.float32)
    V = rng.uniform(-0.01, 0.01, (d, 256, K)).astype(np.float32)
    # Adam state
    mb, mW, mV = 0.0, np.zeros_like(W), np.zeros_like(V)
    vb, vW, vV = 0.0, np.zeros_like(W), np.zeros_like(V)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)
            # forward
            lin = np.sum(W[np.arange(d)[:, None], xb.T], axis=0)  # (bsz,)
            sumV = np.sum(V[np.arange(d)[:, None], xb.T], axis=0)  # (bsz, K)
            sumV2 = np.sum(V[np.arange(d)[:, None], xb.T] ** 2, axis=0)  # (bsz, K)
            inter = 0.5 * np.sum(sumV ** 2 - sumV2, axis=1)  # (bsz,)
            logit = bias + lin + inter
            # logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-logit))
            grad = (p - yb) / bsz  # (bsz,)
            # gradients
            db = np.sum(grad)
            # linear weights
            dW = np.zeros_like(W)
            for j in range(d):
                np.add.at(dW[j], xb[:, j], grad)
            # embeddings
            dV = np.zeros_like(V)
            for j in range(d):
                vj = V[j, xb[:, j]]                 # (bsz, K)
                sumV_j = sumV - vj                  # (bsz, K)
                # grad for V[j, xb] = grad[:,None] * sumV_j
                g = grad[:, None] * sumV_j
                np.add.at(dV[j], xb[:, j], g)
            # L2
            dW += L2 * W
            dV += L2 * V
            # Adam update
            t += 1
            mb = 0.9 * mb + 0.1 * db
            mW = 0.9 * mW + 0.1 * dW
            mV = 0.9 * mV + 0.1 * dV
            vb = 0.999 * vb + 0.001 * db * db
            vW = 0.999 * vW + 0.001 * dW * dW
            vV = 0.999 * vV + 0.001 * dV * dV
            bias -= LR * (mb / (1 - 0.9 ** t)) / (math.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            V -= LR * (mV / (1 - 0.9 ** t)) / (np.sqrt(vV / (1 - 0.999 ** t)) + 1e-8)
    return bias, W, V


def predict_fm(X, bias, W, V):
    n, d = X.shape
    lin = np.sum(W[np.arange(d)[:, None], X.T], axis=0)
    sumV = np.sum(V[np.arange(d)[:, None], X.T], axis=0)
    sumV2 = np.sum(V[np.arange(d)[:, None], X.T] ** 2, axis=0)
    inter = 0.5 * np.sum(sumV ** 2 - sumV2, axis=1)
    logit = bias + lin + inter
    return (logit > 0).astype(np.int64)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    tune_size = n // 5
    train_size = n - tune_size
    rng = np.random.default_rng(SEED)

    # choose K on tuning split
    best_K, best_acc = CANDIDATE_K[0], -1.0
    tune_epochs = min(50, math.ceil(SAMPLES / train_size))
    for K in CANDIDATE_K:
        rng_tune = np.random.default_rng(SEED + K)  # independent but deterministic
        bias, W, V = train_fm(X[:train_size], y[:train_size], K, tune_epochs, rng_tune)
        pred = predict_fm(X[train_size:], bias, W, V)
        acc = accuracy(y[train_size:], pred)
        if acc > best_acc:
            best_acc, best_K = acc, K

    # retrain on all data with best K
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    bias, W, V = train_fm(X, y, best_K, epochs, rng)

    # write weights
    magic = 0x464D3231  # 'FM21'
    out = struct.pack("<4i", magic, d, best_K, C)
    out += np.array([bias], dtype=np.float32).tobytes()
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: 1 byte class (0/1). */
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
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d < 1 || d > 256 || K < 1 || K > 256) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *W = p + 1;
    const float *V = W + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sumV = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin = 0.0f;
        memset(sumV, 0, sizeof(float) * K);
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            lin += W[(long)j * 256 + v];
            const float *vj = V + ((long)j * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) sumV[kk] += vj[kk];
        }
        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            float sv = sumV[kk];
            inter += 0.5f * (sv * sv);
        }
        /* subtract sum of squares */
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            const float *vj = V + ((long)j * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) inter -= 0.5f * vj[kk] * vj[kk];
        }
        float logit = bias + lin + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```