```hypothesis
Factorization Machines (label-fm) capture pairwise pixel interactions with a low-rank latent space (k=8), which suits the 8x8 digit structure. Multinomial logistic loss with Adam yields strong accuracy; inference costs O(C*d*k) ~5k ops/item. If dev accuracy <0.979 or Ir/item >40k, the approach fails.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (tuned on last 20% of train.in)
SEED = 1
LR = 3e-3
L2_CANDIDATES = [1e-4, 1e-3, 1e-2]
K = 8
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_forward(x, w0, W, V, means, stds):
    """x: (n, d) standardized already. Returns scores (n, C)."""
    n, d = x.shape
    C = w0.shape[0]
    k = V.shape[2]
    # linear part
    scores = x @ W + w0  # (n, C)
    # interaction part
    for c in range(C):
        for f in range(k):
            v = V[:, f, c]  # (d,)
            sum_vx = x @ v  # (n,)
            sum_v2x2 = x @ (v * v)  # (n,) because x^2 * v^2 summed over i
            scores[:, c] += 0.5 * (sum_vx * sum_vx - sum_v2x2)
    return scores


def fm_backward(x, y, w0, W, V, scores):
    """Compute gradients for one batch. x: (b, d), y: (b,)."""
    b, d = x.shape
    C = w0.shape[0]
    k = V.shape[2]
    # softmax gradient
    max_s = scores.max(axis=1, keepdims=True)
    exp_s = np.exp(scores - max_s)
    probs = exp_s / exp_s.sum(axis=1, keepdims=True)
    probs[np.arange(b), y] -= 1.0
    g = probs / b  # (b, C)

    grad_w0 = g.sum(axis=0)  # (C,)
    grad_W = x.T @ g  # (d, C)

    grad_V = np.zeros_like(V)  # (d, k, C)
    # For each class and factor
    for c in range(C):
        gc = g[:, c]  # (b,)
        for f in range(k):
            v = V[:, f, c]  # (d,)
            sum_vx = x @ v  # (b,)
            # derivative of interaction term w.r.t V_{j,f,c}
            # d inter / d V_j = x_j * (sum_vx - V_j * x_j)
            # So for each example: x_j * (sum_vx - V_j * x_j)
            # We can compute as: x * (sum_vx[:, None] - x * v[None, :])
            # Then multiply by gc[:, None] and average over batch
            term = x * (sum_vx[:, None] - x * v[None, :])  # (b, d)
            grad_V[:, f, c] = (gc[:, None] * term).sum(axis=0)

    return grad_w0, grad_W, grad_V


def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_raw.shape[1]

    # Standardize features (ordinal 0..16)
    means = X_raw.mean(axis=0).astype(np.float64)
    stds = X_raw.std(axis=0).astype(np.float64)
    stds[stds == 0] = 1.0
    X = (X_raw - means) / stds  # (n, d)

    n = X.shape[0]
    # Split: last 20% for tuning
    split = int(0.8 * n)
    idx = np.arange(n)
    train_idx, tune_idx = idx[:split], idx[split:]
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    rng = np.random.default_rng(SEED)

    best_acc = -1.0
    best_L2 = L2_CANDIDATES[0]
    best_params = None

    for L2 in L2_CANDIDATES:
        # Initialize parameters
        w0 = np.zeros(C, np.float32)
        W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
        V = (rng.uniform(-1, 1, (d, K, C)) * math.sqrt(6.0 / (d * K))).astype(np.float32)
        params = [w0, W, V]
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0

        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_train)))
        for _ in range(epochs):
            order = rng.permutation(len(X_train))
            for s in range(0, len(X_train), BATCH):
                idx_batch = order[s:s + BATCH]
                xb = X_train[idx_batch].astype(np.float32)
                yb = y_train[idx_batch]

                scores = fm_forward(xb, w0, W, V, means, stds)
                gw0, gW, gV = fm_backward(xb, yb, w0, W, V, scores)

                # Add L2 regularization
                gW += L2 * W
                gV += L2 * V

                grads = [gw0.astype(np.float32), gW.astype(np.float32), gV.astype(np.float32)]
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m, v = state[i]
                    m *= 0.9; m += 0.1 * gr
                    v *= 0.999; v += 0.001 * gr * gr
                    m_hat = m / (1 - 0.9 ** t)
                    v_hat = v / (1 - 0.999 ** t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Evaluate on tuning split
        tune_scores = fm_forward(X_tune.astype(np.float32), w0, W, V, means, stds)
        tune_pred = tune_scores.argmax(axis=1)
        acc = (tune_pred == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_L2 = L2
            best_params = (w0.copy(), W.copy(), V.copy())

    # Retrain on all data with best L2
    w0, W, V = best_params
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in [w0, W, V]]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s + BATCH]
            xb = X[idx_batch].astype(np.float32)
            yb = y[idx_batch]

            scores = fm_forward(xb, w0, W, V, means, stds)
            gw0, gW, gV = fm_backward(xb, yb, w0, W, V, scores)
            gW += best_L2 * W
            gV += best_L2 * V

            grads = [gw0.astype(np.float32), gW.astype(np.float32), gV.astype(np.float32)]
            t += 1
            for i, (p, gr) in enumerate(zip([w0, W, V], grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Magic: 0x464D3100 ("FM1\0")
    magic = 0x464D3100
    header = struct.pack("<4i", magic, d, K, C)
    # means, stds (float32)
    body = means.astype("<f4").tobytes() + stds.astype("<f4").tobytes()
    # w0, W, V
    body += w0.astype("<f4").tobytes()
    body += W.astype("<f4").tobytes()
    body += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D3100) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad dims\n"); return 3; }

    // Expected size: header(16) + means(d) + stds(d) + w0(C) + W(d*C) + V(d*K*C) all float32
    long expected = 16 + 4L * (2L * d + C + (long)d * C + (long)d * K * C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *means = (const float *)(wb + 16);
    const float *stds = means + d;
    const float *w0 = stds + d;
    const float *W = w0 + C;
    const float *V = W + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_std = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);
    float *sum_vx = malloc(sizeof(float) * K);
    float *sum_v2x2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Standardize
        for (int j = 0; j < d; j++) {
            x_std[j] = (xi[j] - means[j]) / stds[j];
        }

        // Linear part
        for (int c = 0; c < C; c++) {
            scores[c] = w0[c];
            for (int j = 0; j < d; j++) {
                scores[c] += x_std[j] * W[(long)j * C + c];
            }
        }

        // Interaction part
        for (int c = 0; c < C; c++) {
            for (int f = 0; f < K; f++) {
                sum_vx[f] = 0.0f;
                sum_v2x2[f] = 0.0f;
                for (int j = 0; j < d; j++) {
                    float v = V[((long)j * K + f) * C + c];
                    sum_vx[f] += x_std[j] * v;
                    sum_v2x2[f] += x_std[j] * x_std[j] * v * v;
                }
                scores[c] += 0.5f * (sum_vx[f] * sum_vx[f] - sum_v2x2[f]);
            }
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```