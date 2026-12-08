```hypothesis
Factorization Machine (FM) with rank k=2..4 on raw 14-byte features captures pairwise interactions (e.g., education×occupation) that linear models miss. FM inference is O(d*k) ~ 100 FLOPs/item, far cheaper than GBDT/MLP. If dev accuracy ≤0.8524 at <1000 Ir/item, the interaction signal is too weak for this encoding.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
SAMPLES = 600000
BATCH = 64
MAX_EPOCHS = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_fm(X, y, C, d, k, lr, l2):
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    linear = (rng.normal(0, 0.01, (C, d, 256))).astype(np.float32)
    factor = (rng.normal(0, 0.01, (C, d, 256, k))).astype(np.float32)
    bias = np.zeros(C, dtype=np.float32)

    params = [linear, factor, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    x_T = X.T  # (d, n)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (B, d)
            yy = y[idx]         # (B,)
            B = len(idx)
            x_Tb = x.T          # (d, B)

            # Forward
            scores = np.zeros((B, C), dtype=np.float32)
            for c in range(C):
                scores[:, c] = bias[c]
                lin_vals = linear[c, np.arange(d)[:, None], x_Tb]   # (d, B)
                scores[:, c] += lin_vals.sum(axis=0)
                for f in range(k):
                    fac_vals = factor[c, np.arange(d)[:, None], x_Tb, f]  # (d, B)
                    sum_v = fac_vals.sum(axis=0)
                    sum_v2 = (fac_vals * fac_vals).sum(axis=0)
                    scores[:, c] += 0.5 * (sum_v * sum_v - sum_v2)

            # Softmax gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_scores = probs / B  # (B, C)

            # Gradients
            grad_linear = np.zeros_like(linear)
            grad_factor = np.zeros_like(factor)
            grad_bias = np.zeros_like(bias)

            for c in range(C):
                g = grad_scores[:, c]
                grad_bias[c] = g.sum()
                for j in range(d):
                    grad_linear[c, j] = np.bincount(x[:, j], weights=g, minlength=256)
                for f in range(k):
                    fac_vals = factor[c, np.arange(d)[:, None], x_Tb, f]
                    sum_v = fac_vals.sum(axis=0)
                    for j in range(d):
                        v = fac_vals[j]
                        grad = g * (sum_v - v)
                        grad_factor[c, j, :, f] += np.bincount(x[:, j], weights=grad, minlength=256)

            grad_linear += l2 * linear
            grad_factor += l2 * factor

            grads = [grad_linear, grad_factor, grad_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    return linear, factor, bias


def evaluate_fm(weights, X, y, C, d, k):
    linear, factor, bias = weights
    n = X.shape[0]
    x_T = X.T
    scores = np.zeros((n, C), dtype=np.float32)
    for c in range(C):
        scores[:, c] = bias[c]
        lin_vals = linear[c, np.arange(d)[:, None], x_T]
        scores[:, c] += lin_vals.sum(axis=0)
        for f in range(k):
            fac_vals = factor[c, np.arange(d)[:, None], x_T, f]
            sum_v = fac_vals.sum(axis=0)
            sum_v2 = (fac_vals * fac_vals).sum(axis=0)
            scores[:, c] += 0.5 * (sum_v * sum_v - sum_v2)
    preds = scores.argmax(axis=1)
    return (preds == y).mean()


def save_weights(path, weights, C, d, k):
    linear, factor, bias = weights
    magic = 0x464D3132  # "FM12"
    header = struct.pack("<4i", magic, d, k, C)
    body = linear.astype("<f4").tobytes() + factor.astype("<f4").tobytes() + bias.astype("<f4").tobytes()
    open(path, "wb").write(header + body)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 14

    n = X.shape[0]
    split = int(n * 0.8)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]

    best_acc = -1.0
    best_params = None
    best_weights = None

    for k in [2, 4, 8]:
        for lr in [1e-2, 3e-3, 1e-3]:
            for l2 in [1e-4, 1e-3, 1e-2]:
                weights = train_fm(X_train, y_train, C, d, k, lr, l2)
                acc = evaluate_fm(weights, X_tune, y_tune, C, d, k)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (k, lr, l2)
                    best_weights = weights

    print(f"Best: k={best_params[0]}, lr={best_params[1]}, l2={best_params[2]}, tune_acc={best_acc:.4f}", file=sys.stderr)

    k, lr, l2 = best_params
    final_weights = train_fm(X, y, C, d, k, lr, l2)
    save_weights(sys.argv[4], final_weights, C, d, k)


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
    if (nw < 16 || hd[0] != 0x464D3132) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d != 14 || k < 1 || k > 8) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * ((long)C * d * 256 + (long)C * d * 256 * k + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *factor = linear + (long)C * d * 256;
    const float *bias = factor + (long)C * d * 256 * k;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float scores[2] = {bias[0], bias[1]};

        for (int c = 0; c < C; c++) {
            const float *lin_c = linear + (long)c * d * 256;
            for (int j = 0; j < d; j++) scores[c] += lin_c[(long)j * 256 + xi[j]];
        }

        for (int c = 0; c < C; c++) {
            const float *fac_c = factor + (long)c * d * 256 * k;
            for (int f = 0; f < k; f++) {
                float sum_v = 0.0f, sum_v2 = 0.0f;
                for (int j = 0; j < d; j++) {
                    float v = fac_c[((long)j * 256 + xi[j]) * k + f];
                    sum_v += v; sum_v2 += v * v;
                }
                scores[c] += 0.5f * (sum_v * sum_v - sum_v2);
            }
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```