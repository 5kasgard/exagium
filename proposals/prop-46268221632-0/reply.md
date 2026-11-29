```hypothesis
Factorization Machines (FM) model pairwise feature interactions via low-rank embeddings, which are known to excel on tabular data with mixed categorical/ordinal features like Adult. With a small latent dimension (k=8), the FM adds only ~140KB to the linear model and computes in O(d·k) per item, keeping inference fast. If dev accuracy does not exceed label-linear's 0.8524, it indicates pairwise interactions alone are insufficient for this dataset.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
K_GRID = [4, 8, 12]          # latent dimensions to try
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 50
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_fm(X, y, C, d, k, lr, l2, batch, epochs, rng, X_val=None, y_val=None):
    n = X.shape[0]
    # Parameters per class: bias[C], linear[d,256,C], V[C,d,256,k]
    bias = np.zeros(C, np.float32)
    linear = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    V = rng.normal(0, 0.01, (C, d, 256, k)).astype(np.float32)
    # Adam state
    params = [bias, linear, V]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(Xb):
        # Xb: (b, d) uint8
        bsize = Xb.shape[0]
        logits = np.zeros((bsize, C), np.float32)
        # linear part
        for c in range(C):
            logits[:, c] = bias[c] + np.sum(linear[np.arange(d), Xb.T, c], axis=0)
        # FM interaction part
        for c in range(C):
            for f in range(k):
                Vf = V[c, :, :, f]  # (d, 256)
                vals = Vf[np.arange(d), Xb.T]  # (d, b)
                sum_f = np.sum(vals, axis=0)
                sum_sq_f = np.sum(vals * vals, axis=0)
                logits[:, c] += 0.5 * (sum_f * sum_f - sum_sq_f)
        return logits

    def loss_grad(logits, yb):
        # softmax cross-entropy gradient
        max_log = logits.max(axis=1, keepdims=True)
        exp_log = np.exp(logits - max_log)
        probs = exp_log / exp_log.sum(axis=1, keepdims=True)
        probs[np.arange(len(yb)), yb] -= 1.0
        return probs.astype(np.float32)  # dL/dlogits

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            Xb, yb = X[idx], y[idx]
            logits = forward(Xb)
            g_logits = loss_grad(logits, yb)  # (b, C)

            # gradients
            g_bias = np.zeros_like(bias)
            g_linear = np.zeros_like(linear)
            g_V = np.zeros_like(V)

            for c in range(C):
                gc = g_logits[:, c]  # (b,)
                g_bias[c] = gc.sum()
                # linear gradient
                for j in range(d):
                    vals = Xb[:, j]
                    np.add.at(g_linear[j, :, c], vals, gc)
                # V gradient
                for f in range(k):
                    Vf = V[c, :, :, f]
                    for j in range(d):
                        vals = Xb[:, j]
                        vj = Vf[j, vals]  # (b,)
                        sum_f = np.sum(Vf[np.arange(d), Xb.T], axis=0)  # (b,)
                        # d(interaction)/dV = (sum_f - vj) * gc
                        gv = (sum_f - vj) * gc
                        np.add.at(g_V[c, j, :, f], vals, gv)

            # L2 regularization
            g_linear += l2 * linear
            g_V += l2 * V

            grads = [g_bias, g_linear, g_V]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    if X_val is not None:
        logits_val = forward(X_val)
        pred = logits_val.argmax(axis=1)
        acc = (pred == y_val).mean()
        return params, acc
    return params, None

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    # Split: last 20% for tuning
    val_start = int(0.8 * n)
    X_train, y_train = X[:val_start], y[:val_start]
    X_val, y_val = X[val_start:], y[val_start:]

    rng = np.random.default_rng(SEED)
    best_k, best_acc = K_GRID[0], -1
    best_params = None

    for k in K_GRID:
        rng_k = np.random.default_rng(SEED + k)  # deterministic per k
        params, acc = train_fm(X_train, y_train, C, d, k, LR, L2, BATCH, EPOCHS, rng_k, X_val, y_val)
        if acc > best_acc:
            best_acc, best_k, best_params = acc, k, params

    # Retrain on full data with best k
    rng_full = np.random.default_rng(SEED + best_k + 100)
    final_params, _ = train_fm(X, y, C, d, best_k, LR, L2, BATCH, EPOCHS, rng_full)

    bias, linear, V = final_params
    # Pack weights: magic, d, C, k, bias[C], linear[d*256*C], V[C*d*256*k]
    magic = 0x464D5442  # "BTMF"
    out = struct.pack("<4i", magic, d, C, best_k)
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D5442) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], k = hd[3];
    if (C < 1 || C > 256 || k < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }

    size_t expected = 16
        + (size_t)C * 4
        + (size_t)d * 256 * C * 4
        + (size_t)C * d * 256 * k * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *bias = p; p += C;
    const float *linear = p; p += (size_t)d * 256 * C;
    const float *V = p;  // C * d * 256 * k

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        // linear part
        for (int c = 0; c < C; c++) logits[c] = bias[c];
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            for (int c = 0; c < C; c++) {
                logits[c] += linear[((size_t)j * 256 + v) * C + c];
            }
        }

        // FM interaction part
        for (int c = 0; c < C; c++) {
            for (int f = 0; f < k; f++) {
                float sum_f = 0.0f, sum_sq_f = 0.0f;
                for (int j = 0; j < d; j++) {
                    unsigned char v = xi[j];
                    float val = V[((size_t)c * d * 256 * k) + ((size_t)j * 256 * k) + (v * k) + f];
                    sum_f += val;
                    sum_sq_f += val * val;
                }
                logits[c] += 0.5f * (sum_f * sum_f - sum_sq_f);
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```