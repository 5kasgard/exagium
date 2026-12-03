```hypothesis
Family: label-fm (Factorization Machine). 
Why: Optdigits pixels have strong pairwise correlations (strokes, loops) that linear models miss. 
FM captures all pairwise interactions via K latent factors with O(d*K + C*K) inference cost, 
much faster than GBDT/MLP/knn. With K=8, adds ~2x weight size vs linear but should reach ~97%+ accuracy.
Failure: If dev accuracy <= 0.9613 (linear baseline) or instructions/item > 20000 (GBDT territory).
```
```python
import json, math, struct, sys

import numpy as np

K_CHOICES = [4, 8, 12, 16]
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_model(X, y, C, K, rng, n_epochs):
    n, d = X.shape
    W = (rng.uniform(-1, 1, (d, 256, C)) * math.sqrt(6.0 / (256 * C))).astype(np.float32)
    V = (rng.uniform(-1, 1, (d, 256, K)) * math.sqrt(6.0 / (256 * K))).astype(np.float32)
    U = (rng.uniform(-1, 1, (C, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b = np.zeros(C, np.float32)

    params = [W, V, U, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            bs = len(idx)

            linear_scores = np.zeros((bs, C), np.float32)
            for j in range(d):
                linear_scores += W[j, xb[:, j], :]
            linear_scores += b

            S = np.zeros((bs, K), np.float32)
            Q = np.zeros((bs, K), np.float32)
            for j in range(d):
                v_vals = V[j, xb[:, j], :]
                S += v_vals
                Q += v_vals * v_vals
            I = (S * S - Q) * 0.5
            inter_scores = I @ U.T

            scores = linear_scores + inter_scores
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            g = probs / bs

            grad_W = np.zeros_like(W)
            for j in range(d):
                np.add.at(grad_W[j], xb[:, j], g)
            grad_W += L2 * W

            grad_b = g.sum(axis=0) + L2 * b

            grad_U = g.T @ I + L2 * U

            h = g @ U
            grad_V = np.zeros_like(V)
            for j in range(d):
                v_idx = xb[:, j]
                for f in range(K):
                    factor = h[:, f] * (S[:, f] - V[j, v_idx, f])
                    np.add.at(grad_V[j, :, f], v_idx, factor)
            grad_V += L2 * V

            grads = [grad_W, grad_V, grad_U, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    return W, V, U, b


def evaluate(X, y, C, K, W, V, U, b):
    n, d = X.shape
    linear_scores = np.zeros((n, C), np.float32)
    for j in range(d):
        linear_scores += W[j, X[:, j], :]
    linear_scores += b

    S = np.zeros((n, K), np.float32)
    Q = np.zeros((n, K), np.float32)
    for j in range(d):
        v_vals = V[j, X[:, j], :]
        S += v_vals
        Q += v_vals * v_vals
    I = (S * S - Q) * 0.5
    inter_scores = I @ U.T

    scores = linear_scores + inter_scores
    preds = scores.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = len(X_all)

    split = int(n * 0.8)
    X_train, X_tune = X_all[:split], X_all[split:]
    y_train, y_tune = y_all[:split], y_all[split:]

    rng = np.random.default_rng(SEED)
    n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_train)))

    best_K = K_CHOICES[0]
    best_acc = -1.0
    for K in K_CHOICES:
        W, V, U, b = train_model(X_train, y_train, C, K, rng, n_epochs)
        acc = evaluate(X_tune, y_tune, C, K, W, V, U, b)
        if acc > best_acc:
            best_acc = acc
            best_K = K

    n_epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    rng = np.random.default_rng(SEED)
    W, V, U, b = train_model(X_all, y_all, C, best_K, rng, n_epochs_full)

    magic = 0x464D4C31
    out = struct.pack("<4i", magic, d, best_K, C)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += U.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64) { fprintf(stderr, "bad weights params\n"); return 3; }

    long expected = 16
        + 4L * d * 256 * C
        + 4L * d * 256 * K
        + 4L * C
        + 4L * C * K;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *V = linear + (long)d * 256 * C;
    const float *b = V + (long)d * 256 * K;
    const float *U = b + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *S = malloc(sizeof(float) * K);
    float *Q = malloc(sizeof(float) * K);
    float *I = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < K; f++) { S[f] = 0.0f; Q[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin_row = linear + ((long)j * 256 + v) * C;
            const float *V_row = V + ((long)j * 256 + v) * K;
            for (int c = 0; c < C; c++) scores[c] += lin_row[c];
            for (int f = 0; f < K; f++) {
                float val = V_row[f];
                S[f] += val;
                Q[f] += val * val;
            }
        }

        for (int f = 0; f < K; f++) I[f] = (S[f] * S[f] - Q[f]) * 0.5f;

        for (int c = 0; c < C; c++) {
            const float *U_row = U + (long)c * K;
            float sum = 0.0f;
            for (int f = 0; f < K; f++) sum += U_row[f] * I[f];
            scores[c] += sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```