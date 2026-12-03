```hypothesis
Family: label-deepmlp (two-hidden-layer MLP with per-feature embeddings).
Why: Adult data has non-linear feature interactions that a single ReLU layer (label-mlp16) only partially captures. A second hidden layer allows composition of features, while per-feature embeddings keep inference fast (lookup + two matvecs). Tuning H1,H2 on the last 20% of train should yield >0.8524 dev accuracy; if dev accuracy ≤ label-linear or inference cost exceeds label-mlp16, the hypothesis fails.
```

```python
"""label-deepmlp: two-hidden-layer MLP with per-feature embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x44454550, d, H1, H2, C; float32 T[d][256][H1], b1[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH = 3e-3, 1e-4, 64
MAX_EPOCHS = 200
PATIENCE = 10
CONFIGS = [(64, 32), (128, 64), (32, 16), (256, 128)]  # (H1, H2)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(logits, y):
    return np.mean(np.argmax(logits, axis=1) == y)


def forward(X, params):
    T, b1, W2, b2, W3, b3 = params['T'], params['b1'], params['W2'], params['b2'], params['W3'], params['b3']
    d = X.shape[1]
    emb = T[np.arange(d)[:, None], X.T, :]          # (d, batch, H1)
    sum_emb = emb.transpose(1, 0, 2).sum(axis=1)    # (batch, H1)
    a1 = sum_emb + b1
    h1 = np.maximum(a1, 0)
    a2 = h1 @ W2 + b2
    h2 = np.maximum(a2, 0)
    logits = h2 @ W3 + b3
    return logits, (h1, h2, a1, a2, sum_emb)


def backward(X, y, params, cache, grad_logits):
    T, b1, W2, b2, W3, b3 = params['T'], params['b1'], params['W2'], params['b2'], params['W3'], params['b3']
    h1, h2, a1, a2, sum_emb = cache
    batch = X.shape[0]
    d = X.shape[1]

    grad_W3 = h2.T @ grad_logits
    grad_b3 = grad_logits.sum(axis=0)

    grad_h2 = grad_logits @ W3.T
    grad_a2 = grad_h2 * (a2 > 0)

    grad_W2 = h1.T @ grad_a2
    grad_b2 = grad_a2.sum(axis=0)

    grad_h1 = grad_a2 @ W2.T
    grad_a1 = grad_h1 * (a1 > 0)

    grad_b1 = grad_a1.sum(axis=0)
    grad_sum_emb = grad_a1

    grad_T = np.zeros_like(T)
    for j in range(d):
        np.add.at(grad_T[j], X[:, j], grad_sum_emb)

    # L2 regularization
    grad_T += L2 * T
    grad_W2 += L2 * W2
    grad_W3 += L2 * W3

    return {'T': grad_T, 'b1': grad_b1, 'W2': grad_W2, 'b2': grad_b2, 'W3': grad_W3, 'b3': grad_b3}


def adam_step(params, grads, state, t, lr):
    for key in params:
        p, g = params[key], grads[key]
        m, v = state[key]
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)


def init_params(d, H1, H2, C, rng):
    # He initialization for ReLU
    scale_T = math.sqrt(2.0 / H1)
    scale_W2 = math.sqrt(2.0 / H2)
    scale_W3 = math.sqrt(2.0 / C)
    T = rng.uniform(-scale_T, scale_T, (d, 256, H1)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = rng.uniform(-scale_W2, scale_W2, (H1, H2)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = rng.uniform(-scale_W3, scale_W3, (H2, C)).astype(np.float32)
    b3 = np.zeros(C, np.float32)
    return {'T': T, 'b1': b1, 'W2': W2, 'b2': b2, 'W3': W3, 'b3': b3}


def train_model(X, y, H1, H2, C, epochs, rng, eval_data=None):
    n, d = X.shape
    params = init_params(d, H1, H2, C, rng)
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    best_params = None
    best_acc = -1.0
    best_epoch = 0
    patience_cnt = 0
    t = 0

    for epoch in range(1, epochs + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logits, cache = forward(Xb, params)
            # softmax cross-entropy gradient
            P = np.exp(logits - logits.max(axis=1, keepdims=True))
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yb)), yb] -= 1.0
            grad_logits = (P / len(yb)).astype(np.float32)
            grads = backward(Xb, yb, params, cache, grad_logits)
            t += 1
            adam_step(params, grads, state, t, LR)

        if eval_data is not None:
            Xev, yev = eval_data
            logits_ev, _ = forward(Xev, params)
            acc = accuracy(logits_ev, yev)
            if acc > best_acc:
                best_acc = acc
                best_params = {k: v.copy() for k, v in params.items()}
                best_epoch = epoch
                patience_cnt = 0
            else:
                patience_cnt += 1
            if patience_cnt >= PATIENCE:
                break

    if best_params is not None:
        params = best_params
    return params, best_epoch


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(X)
    split = int(0.8 * n)
    train_X, train_y = X[:split], y[:split]
    tune_X, tune_y = X[split:], y[split:]

    base_rng = np.random.default_rng(SEED)
    best_config = None
    best_tune_acc = -1.0
    best_epoch = 0
    best_params = None

    for H1, H2 in CONFIGS:
        # deterministic sub-rng for this config
        cfg_seed = base_rng.integers(2**32)
        rng = np.random.default_rng(cfg_seed)
        params, epoch = train_model(train_X, train_y, H1, H2, C, MAX_EPOCHS, rng, (tune_X, tune_y))
        logits, _ = forward(tune_X, params)
        acc = accuracy(logits, tune_y)
        if acc > best_tune_acc:
            best_tune_acc = acc
            best_config = (H1, H2)
            best_epoch = epoch
            best_params = params

    # Retrain on full data with best config for best_epoch epochs
    H1, H2 = best_config
    final_rng = np.random.default_rng(base_rng.integers(2**32))
    final_params, _ = train_model(X, y, H1, H2, C, best_epoch, final_rng, eval_data=None)

    # Export weights
    T, b1, W2, b2, W3, b3 = final_params['T'], final_params['b1'], final_params['W2'], final_params['b2'], final_params['W3'], final_params['b3']
    magic = 0x44454550  # "DEEP"
    header = struct.pack("<5i", magic, d, H1, H2, C)
    body = (T.astype("<f4").tobytes() +
            b1.astype("<f4").tobytes() +
            W2.astype("<f4").tobytes() +
            b2.astype("<f4").tobytes() +
            W3.astype("<f4").tobytes() +
            b3.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-deepmlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: one byte class index (argmax). */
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
    if (nw < 20 || hd[0] != 0x44454550) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad class count\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *b1 = T + (long)d * 256 * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* first layer: sum embeddings + bias, ReLU */
        for (int u = 0; u < H1; u++) h1[u] = b1[u];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H1;
            for (int u = 0; u < H1; u++) h1[u] += t[u];
        }
        for (int u = 0; u < H1; u++) if (h1[u] < 0.0f) h1[u] = 0.0f;

        /* second layer: h1 @ W2 + b2, ReLU */
        for (int v = 0; v < H2; v++) {
            float sum = b2[v];
            for (int u = 0; u < H1; u++) sum += h1[u] * W2[(long)u * H2 + v];
            h2[v] = sum > 0.0f ? sum : 0.0f;
        }

        /* output layer: h2 @ W3 + b3 */
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int v = 0; v < H2; v++) sum += h2[v] * W3[(long)v * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```