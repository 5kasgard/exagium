```hypothesis
The label-rbf family uses a small set of prototypes (30) with Gaussian RBF activations and a linear output layer.
It should capture non-linear decision boundaries better than label-linear while keeping inference cheap:
~30 prototypes × 64 pixels distance computations + 30×10 output weights.
If accuracy stays near label-linear (0.961), the prototypes or gamma are poorly chosen.
```
```python
"""label-rbf: RBF network with fixed prototypes and linear output.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Prototypes: random subset of training data.
RBF features: exp(-gamma * ||x - p||^2). Linear layer trained with Adam (same as label-linear).
Weights format: magic 0x52424631, d, P, C, gamma, prototypes[P*d] (uint8), W[P*C] (float32), b[C] (float32)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
P = 30               # number of prototypes
GAMMA = 0.1          # RBF width parameter


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def rbf_features(X, protos, gamma):
    # X: n x d (uint8), protos: P x d (uint8) -> n x P float32
    n, d = X.shape
    P = protos.shape[0]
    Z = np.empty((n, P), dtype=np.float32)
    Xf = X.astype(np.float32)
    Pf = protos.astype(np.float32)
    for i in range(P):
        diff = Xf - Pf[i]
        dist2 = np.sum(diff * diff, axis=1)
        Z[:, i] = np.exp(-gamma * dist2)
    return Z


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # choose prototypes: random subset of training data
    idx = rng.choice(X.shape[0], size=P, replace=False)
    protos = X[idx].copy()  # P x d uint8

    # compute RBF features for all training data
    Z = rbf_features(X, protos, GAMMA).astype(np.float32)
    n, k = Z.shape  # k == P

    # linear output layer (logistic regression)
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s + BATCH]
            z, yy = Z[idx_batch], y[idx_batch]
            # softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P_ = np.exp(S)
            P_ /= P_.sum(axis=1, keepdims=True)
            P_[np.arange(len(yy)), yy] -= 1.0
            g = (P_ / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    # magic, d, P, C, gamma, prototypes, W, b
    out = struct.pack("<4if", 0x52424631, d, P, C, GAMMA)
    out += protos.astype(np.uint8).tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rbf inference: ./infer weights.bin in.rec N
 * Input record: d bytes (uint8). Output: one byte class index.
 * Weights: magic 0x52424631, d, P, C, gamma, prototypes[P*d] (uint8), W[P*C] (float32), b[C] (float32). */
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
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x52424631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], P = hd[2], C = hd[3];
    float gamma = *(float *)(wb + 16);
    if (d < 1 || P < 1 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + (long)P * d + 4L * ((long)P * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const unsigned char *protos = wb + 20;
    const float *W = (const float *)(wb + 20 + (long)P * d);
    const float *b = W + (long)P * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *act = malloc(sizeof(float) * P);
    float *sc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // compute RBF activations
        for (int p = 0; p < P; p++) {
            const unsigned char *pr = protos + (long)p * d;
            float dist2 = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - (float)pr[j];
                dist2 += diff * diff;
            }
            act[p] = expf(-gamma * dist2);
        }

        // linear output layer
        for (int c = 0; c < C; c++) sc[c] = b[c];
        for (int p = 0; p < P; p++) {
            float ap = act[p];
            const float *wp = W + (long)p * C;
            for (int c = 0; c < C; c++) sc[c] += ap * wp[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```