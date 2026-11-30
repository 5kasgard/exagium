```hypothesis
Family: label-fm (Factorization Machine with shared interactions, binary logit).
Why: FM captures pairwise feature interactions with O(d*k) inference cost, effective for tabular data with mixed ordinal/categorical features. A single logit with sigmoid avoids the zero-gradient issue of shared interactions under softmax. Tuning latent dimension k on the 20% tuning split should beat linear at similar latency.
Failure: If dev accuracy ≤ label-linear (0.8524) or instructions/item exceed label-linear by >2×.
```

```python
"""label-fm: Factorization Machine for binary label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Encodes each feature's 256 values with a linear weight and a k-dim latent vector.
Shared interaction across classes; single logit -> scores = [-logit, logit]. Adam, L2, minibatch, epochs tuned on last 20%."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000
K_GRID = [4, 8, 16]  # latent dimensions to try on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_fm(X, y, d, k, rng, n_epochs):
    n = X.shape[0]
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    v = (rng.uniform(-0.01, 0.01, (d, 256, k)) * math.sqrt(6.0 / (256 * k))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w = np.zeros_like(w)
    v_w = np.zeros_like(w)
    m_v = np.zeros_like(v)
    v_v = np.zeros_like(v)
    t = 0

    for _ in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Linear term
            linear = w0 + np.sum(w[np.arange(d), xb.T], axis=0)  # (B,)

            # Interaction term
            v_vals = v[np.arange(d), xb.T]  # (d, B, k)
            v_vals = v_vals.transpose(1, 0, 2)  # (B, d, k)
            S = np.sum(v_vals, axis=1)  # (B, k)
            Q = np.sum(v_vals * v_vals, axis=1)  # (B, k)
            interaction = 0.5 * np.sum(S * S - Q, axis=1)  # (B,)

            logit = linear + interaction
            sigmoid = 1.0 / (1.0 + np.exp(-logit))
            grad_logit = (sigmoid - yb) / B  # (B,)

            # Gradients
            gw0 = np.sum(grad_logit)
            gw = np.zeros_like(w)
            np.add.at(gw, (np.arange(d), xb.T), grad_logit)

            # v gradients: dL/dv[j,val,u] = grad_logit * (S_u - v[j,val,u])
            gv = np.zeros_like(v)
            for j in range(d):
                vj = v_vals[:, j, :]  # (B, k)
                gvj = grad_logit[:, None] * (S - vj)  # (B, k)
                np.add.at(gv[j], xb[:, j], gvj)

            # L2 regularization
            gw += L2 * w
            gv += L2 * v

            # Adam updates
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (math.sqrt(v_w0 / (1 - beta2 ** t)) + eps)

            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * gw * gw
            w -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)

            m_v = beta1 * m_v + (1 - beta1) * gv
            v_v = beta2 * v_v + (1 - beta2) * gv * gv
            v -= LR * (m_v / (1 - beta1 ** t)) / (np.sqrt(v_v / (1 - beta2 ** t)) + eps)

    return w0, w, v


def eval_fm(X, y, w0, w, v, d, k):
    n = X.shape[0]
    linear = w0 + np.sum(w[np.arange(d), X.T], axis=0)
    v_vals = v[np.arange(d), X.T].transpose(1, 0, 2)
    S = np.sum(v_vals, axis=1)
    Q = np.sum(v_vals * v_vals, axis=1)
    interaction = 0.5 * np.sum(S * S - Q, axis=1)
    logit = linear + interaction
    pred = (logit > 0).astype(np.int64)
    return np.mean(pred == y)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)

    # Split: last 20% for tuning
    n = X.shape[0]
    split = int(0.8 * n)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]

    n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / max(1, split)))

    best_k, best_acc = None, -1.0
    for k in K_GRID:
        w0, w, v = train_fm(X_train, y_train, d, k, rng, n_epochs)
        acc = eval_fm(X_tune, y_tune, w0, w, v, d, k)
        if acc > best_acc:
            best_acc, best_k = acc, k

    # Retrain on full data with best_k
    w0, w, v = train_fm(X, y, d, best_k, rng, min(MAX_EPOCHS, math.ceil(SAMPLES / n)))

    # Write weights: magic, d, k, C; then w0, w, v as float32 LE
    magic = 0x464D3132  # "FM12"
    out = struct.pack("<IIII", magic, d, best_k, C)
    out += np.array([w0], dtype=np.float32).tobytes()
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: one byte class index (0 or 1).
 * Weights format: uint32 magic, d, k, C; float32 w0, w[d][256], v[d][256][k]. */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3132) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d < 1 || d > 256 || k < 1 || k > 64) { fprintf(stderr, "bad header\n"); return 3; }

    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *v = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *S = malloc(sizeof(float) * k);
    float *Q = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float logit = w0;
        for (int u = 0; u < k; u++) S[u] = 0.0f, Q[u] = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            logit += w[(long)j * 256 + val];
            const float *vj = v + ((long)j * 256 + val) * k;
            for (int u = 0; u < k; u++) {
                float vju = vj[u];
                S[u] += vju;
                Q[u] += vju * vju;
            }
        }

        float inter = 0.0f;
        for (int u = 0; u < k; u++) inter += 0.5f * (S[u] * S[u] - Q[u]);
        logit += inter;

        unsigned char best = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```