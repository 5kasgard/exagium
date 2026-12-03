```hypothesis
Propose label-fm: a factorization machine with low-rank embeddings per column value.
Captures pairwise interactions missing in label-linear, while inference stays O(d*K) (d=14, K=8).
Tune K in {4,8,16} and lr on the last 20% of train.in, then train on all data.
Fails if dev accuracy ≤ 0.8524 (label-linear) or inference cost exceeds label-linear by >2×.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
L2 = 1e-4
MAX_EPOCHS_FULL = 100
MAX_EPOCHS_TUNE = 20
SAMPLES = 600000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_scores(X, w0, W, V, d, K, C):
    n = X.shape[0]
    scores = np.zeros((n, C), dtype=np.float32)
    for c in range(C):
        lin = w0[c] + np.sum(W[np.arange(d), X, c], axis=1)
        sum_V = np.zeros((n, K), dtype=np.float32)
        sum_sq_V = np.zeros((n, K), dtype=np.float32)
        for j in range(d):
            v = X[:, j]
            Vj = V[j, v, :, c]
            sum_V += Vj
            sum_sq_V += Vj * Vj
        fm = 0.5 * np.sum(sum_V * sum_V - sum_sq_V, axis=1)
        scores[:, c] = lin + fm
    return scores


def train_fm(X, y, d, K, C, epochs, lr, rng):
    w0 = np.zeros(C, dtype=np.float32)
    W = rng.normal(0, 0.01, size=(d, 256, C)).astype(np.float32)
    V = rng.normal(0, 0.01, size=(d, 256, K, C)).astype(np.float32)

    m_w0, v_w0 = np.zeros_like(w0), np.zeros_like(w0)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    n = X.shape[0]

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            t += 1

            scores = compute_scores(Xb, w0, W, V, d, K, C)
            max_s = scores.max(axis=1, keepdims=True)
            exp_s = np.exp(scores - max_s)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            grad_scores = probs
            grad_scores[np.arange(len(yb)), yb] -= 1.0
            grad_scores /= len(yb)

            batch_size = Xb.shape[0]
            sum_V_all = np.zeros((batch_size, K, C), dtype=np.float32)
            for c in range(C):
                for j in range(d):
                    v = Xb[:, j]
                    sum_V_all[:, :, c] += V[j, v, :, c]

            gw0 = np.zeros_like(w0)
            gW = np.zeros_like(W)
            gV = np.zeros_like(V)

            for c in range(C):
                gc = grad_scores[:, c]
                gw0[c] = gc.sum()
                for j in range(d):
                    v = Xb[:, j]
                    np.add.at(gW[j, :, c], v, gc)
                    diff = sum_V_all[:, :, c] - V[j, v, :, c]
                    grad_V_j = diff * gc[:, np.newaxis]
                    for k in range(K):
                        np.add.at(gV[j, :, k, c], v, grad_V_j[:, k])

            gw0 += L2 * w0
            gW += L2 * W
            gV += L2 * V

            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            w0 -= lr * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)

            m_W = beta1 * m_W + (1 - beta1) * gW
            v_W = beta2 * v_W + (1 - beta2) * gW * gW
            W -= lr * (m_W / (1 - beta1 ** t)) / (np.sqrt(v_W / (1 - beta2 ** t)) + eps)

            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * gV * gV
            V -= lr * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

    return w0, W, V


def evaluate(X, y, w0, W, V, d, K, C):
    scores = compute_scores(X, w0, W, V, d, K, C)
    preds = scores.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    split = int(n * 0.8)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    best_acc = -1.0
    best_K, best_lr = 8, 0.01
    for K in (4, 8, 16):
        for lr in (0.01, 0.03):
            rng = np.random.default_rng(SEED)
            w0, W, V = train_fm(X_train, y_train, d, K, C, MAX_EPOCHS_TUNE, lr, rng)
            acc = evaluate(X_val, y_val, w0, W, V, d, K, C)
            if acc > best_acc:
                best_acc, best_K, best_lr = acc, K, lr

    rng = np.random.default_rng(SEED)
    w0, W, V = train_fm(X, y, d, best_K, C, MAX_EPOCHS_FULL, best_lr, rng)

    magic = 0x464D3130
    header = struct.pack("<4i", magic, d, best_K, C)
    out = header + w0.astype("<f4").tobytes() + W.astype("<f4").tobytes() + V.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 16 + 4L * (C + (long)d * 256 * C + (long)d * 256 * K * C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *w0 = (const float *)(hd + 4);
    const float *W = w0 + C;
    const float *V = W + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float scores[256];
        for (int c = 0; c < C; c++) {
            float score = w0[c];
            for (int j = 0; j < d; j++) {
                int v = xi[j];
                score += W[((long)j * 256 + v) * C + c];
            }
            float sum_V[16] = {0};
            float sum_sq_V[16] = {0};
            for (int j = 0; j < d; j++) {
                int v = xi[j];
                const float *Vj = V + (((long)j * 256 + v) * K) * C;
                for (int kk = 0; kk < K; kk++) {
                    float val = Vj[kk * C + c];
                    sum_V[kk] += val;
                    sum_sq_V[kk] += val * val;
                }
            }
            float fm = 0.0f;
            for (int kk = 0; kk < K; kk++) fm += sum_V[kk] * sum_V[kk] - sum_sq_V[kk];
            score += 0.5f * fm;
            scores[c] = score;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```