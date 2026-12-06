```hypothesis
Family: label-fm (Factorization Machine degree 2 with shared latent factors across classes).
Why: Optdigits pixels have local interactions (strokes) that linear models miss; FM captures pairwise interactions with O(d·k) parameters (d=64, k=8) and fast inference (O(d·k) per item).
Failure: If dev accuracy ≤ label-linear (0.9613) or inference cost (Ir/item) ≥ label-linear (5058).
```
```python
"""Factorization Machine (degree 2) for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy.
Encodes ordinal features by z-scoring. Trains a multiclass FM with shared latent factors.
Hyperparameter k (latent dim) chosen on last 20% of train.in (file order), then retrained on all.
Exported weights: magic 0x464D3231, d, k, C; float32 mean[d], std[d], v[d*C], W[d*k], b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
K_CANDIDATES = [4, 8, 12, 16]  # latent dimensions to try on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def split_tuning(X, y):
    n = X.shape[0]
    val_start = int(0.8 * n)
    return (X[:val_start], y[:val_start], X[val_start:], y[val_start:])


def normalize_fit(X):
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    return mean, std


def normalize_apply(X, mean, std):
    return (X - mean) / std


def softmax_logits(logits):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def compute_scores(X, v, W, b):
    # X: (n, d), v: (d, C), W: (d, k), b: (C,)
    linear = X @ v + b  # (n, C)
    if W.size == 0:
        return linear
    a = X @ W  # (n, k)
    X2 = X * X
    W2 = W * W
    a2 = X2 @ W2  # (n, k)
    fm = 0.5 * np.sum(a * a - a2, axis=1, keepdims=True)  # (n, 1)
    return linear + fm


def train_fm(X, y, C, k, epochs, rng):
    n, d = X.shape
    # initialize
    scale_v = math.sqrt(6.0 / (d + C))
    v = rng.uniform(-scale_v, scale_v, (d, C)).astype(np.float32)
    if k > 0:
        scale_w = math.sqrt(6.0 / (d + k))
        W = rng.uniform(-scale_w, scale_w, (d, k)).astype(np.float32)
    else:
        W = np.zeros((d, 0), np.float32)
    b = np.zeros(C, np.float32)
    params = [v, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # forward
            linear = xb @ v + b  # (B, C)
            if k > 0:
                a = xb @ W  # (B, k)
                xb2 = xb * xb
                W2 = W * W
                a2 = xb2 @ W2  # (B, k)
                fm = 0.5 * np.sum(a * a - a2, axis=1, keepdims=True)  # (B, 1)
                logits = linear + fm
            else:
                logits = linear
            probs = softmax_logits(logits)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = (probs / len(yb)).astype(np.float32)  # (B, C)
            # gradients
            g_v = xb.T @ grad_logits + L2 * v  # (d, C)
            g_b = grad_logits.sum(axis=0) + L2 * b  # (C,)
            if k > 0:
                # dL/dW_{j,f} = sum_c grad_logits_{i,c} * x_{i,j} * (a_{i,f} - x_{i,j} W_{j,f})
                # vectorized: for each f, compute (a_f - x_j W_{j,f}) * x_j * sum_c grad_logits_c
                # Actually grad_logits summed over classes? No, the FM term is shared across classes.
                # The derivative of FM term w.r.t W_{j,f} is x_j (a_f - x_j W_{j,f}).
                # This is multiplied by sum_c grad_logits_{i,c} because the FM term is added to all classes equally.
                sum_grad = grad_logits.sum(axis=1, keepdims=True)  # (B, 1)
                # a is (B, k), xb is (B, d), W is (d, k)
                # We need for each f: sum_i sum_grad_i * xb_{i,j} * (a_{i,f} - xb_{i,j} W_{j,f})
                # = sum_i sum_grad_i * xb_{i,j} * a_{i,f} - sum_i sum_grad_i * xb_{i,j}^2 * W_{j,f}
                # Let G = sum_grad (B,1), X = xb (B,d), A = a (B,k)
                # First term: X.T @ (G * A) -> (d, k)
                # Second term: (X^2).T @ G -> (d, 1) * W (broadcast)
                G = sum_grad
                term1 = xb.T @ (G * a)  # (d, k)
                term2 = (xb * xb).T @ G  # (d, 1)
                g_W = term1 - term2 * W + L2 * W
            else:
                g_W = np.zeros_like(W)
            grads = [g_v, g_W, g_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v_adam = state[i]
                m *= 0.9; m += 0.1 * gr
                v_adam *= 0.999; v_adam += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v_adam / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return v, W, b


def evaluate(X, y, v, W, b):
    logits = compute_scores(X, v, W, b)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]

    # ordinal z-scoring
    mean, std = normalize_fit(X.astype(np.float64))
    X_norm = normalize_apply(X.astype(np.float64), mean, std).astype(np.float32)

    # tuning split (last 20% in file order)
    X_tr, y_tr, X_val, y_val = split_tuning(X_norm, y)

    rng = np.random.default_rng(SEED)
    best_k = 0
    best_acc = -1.0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / X_tr.shape[0]))
    for k in K_CANDIDATES:
        rng_k = np.random.default_rng(SEED + k)
        v, W, b = train_fm(X_tr, y_tr, C, k, epochs, rng_k)
        acc = evaluate(X_val, y_val, v, W, b)
        if acc > best_acc:
            best_acc = acc
            best_k = k

    # final training on all data
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / X_norm.shape[0]))
    rng_final = np.random.default_rng(SEED + best_k)
    v, W, b = train_fm(X_norm, y, C, best_k, epochs, rng_final)

    # write weights
    magic = 0x464D3231  # 'FM21'
    out = struct.pack("<4i", magic, d, best_k, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine (degree 2) inference for label tasks.
 * ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Weights format: magic 0x464D3231, d, k, C; float32 mean[d], std[d], v[d*C], W[d*k], b[C]. */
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
    int d = hd[1], k = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * d * 2 + 4L * d * C + 4L * d * k + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *v = std + d;
    const float *W = v + (long)d * C;
    const float *b = W + (long)d * k;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(sizeof(float) * d);
    float *a = k > 0 ? malloc(sizeof(float) * k) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mean[j]) / std[j];
        }
        // linear part
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < d; j++) {
                sum += xnorm[j] * v[(long)j * C + c];
            }
            scores[c] = sum;
        }
        // FM part
        if (k > 0) {
            for (int f = 0; f < k; f++) {
                float af = 0.0f, af2 = 0.0f;
                for (int j = 0; j < d; j++) {
                    float w = W[(long)j * k + f];
                    af += xnorm[j] * w;
                    af2 += xnorm[j] * xnorm[j] * w * w;
                }
                a[f] = af;
                scores[0] += 0.5f * (af * af - af2); // add to first class, will add to all
            }
            // add FM term to all classes
            float fm = 0.0f;
            for (int f = 0; f < k; f++) fm += 0.5f * (a[f] * a[f]);
            // Actually we need to subtract sum_j x_j^2 W_{j,f}^2 per class? The FM term is shared across classes.
            // The formula: 0.5 * sum_f ( (sum_j x_j w_{j,f})^2 - sum_j x_j^2 w_{j,f}^2 )
            // We computed af and af2 inside loop. Let's recompute correctly:
            fm = 0.0f;
            for (int f = 0; f < k; f++) {
                float af = 0.0f, af2 = 0.0f;
                for (int j = 0; j < d; j++) {
                    float w = W[(long)j * k + f];
                    af += xnorm[j] * w;
                    af2 += xnorm[j] * xnorm[j] * w * w;
                }
                fm += 0.5f * (af * af - af2);
            }
            for (int c = 0; c < C; c++) scores[c] += fm;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```