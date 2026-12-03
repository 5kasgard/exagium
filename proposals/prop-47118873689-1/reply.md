```hypothesis
Family: label-mlp-res (residual two-hidden-layer MLP with per-byte first-layer tables).
Why: Character-level language modeling benefits from deeper non-linear features; residual connections ease optimization and allow wider layers without overfitting on 24k examples. The per-byte table trick keeps inference fast (only two dense matrix multiplies after the table sum).
Failure signal: dev accuracy ≤ 0.5157 (label-kn) or instructions/item ≥ 2× label-linear.
```

```python
"""Residual two-hidden-layer MLP with per-byte first-layer tables.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: input (one-hot per byte) -> Linear1 -> ReLU -> h1
              h1 -> Linear2 -> ReLU -> h2
              h1 -> LinearRes -> h2_res
              h2 = ReLU(h2 + h2_res) -> Linear3 -> logits
Exported as per-byte lookup tables for Linear1, then dense weights for the rest.
"""
import json, math, struct, sys

import numpy as np

H1 = 64
H2 = 64
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_cross_entropy_grad(logits, y):
    """Return gradient of cross-entropy w.r.t. logits (already softmaxed)."""
    probs = logits
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]

    # per-position one-hot encoders (only values seen in training)
    encoders = []
    offsets = []
    off = 0
    for j in range(d):
        vals = np.unique(X_bytes[:, j])
        V = len(vals)
        E = np.zeros((256, V), dtype=np.float32)
        E[vals, np.arange(V)] = 1.0
        encoders.append(E)
        offsets.append((off, off + V))
        off += V
    D = off  # total input dimension

    # build full one-hot matrix Z (n, D)
    Z = np.concatenate([E[X_bytes[:, j]] for j, E in enumerate(encoders)], axis=1).astype(np.float32)
    n = Z.shape[0]

    # split: last 20% for tuning (card order)
    split = int(0.8 * n)
    Z_tr, Z_tune = Z[:split], Z[split:]
    y_tr, y_tune = y[:split], y[split:]
    n_tr = Z_tr.shape[0]

    rng = np.random.default_rng(SEED)

    # initialize weights
    W1 = (rng.uniform(-1, 1, (D, H1)) * math.sqrt(6.0 / D)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W_res = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b_res = np.zeros(H2, np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2, W_res, b_res, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Zb, training=True):
        a1 = Zb @ W1 + b1
        h1 = np.maximum(a1, 0)
        a2 = h1 @ W2 + b2
        a_res = h1 @ W_res + b_res
        h2_pre = a2 + a_res
        h2 = np.maximum(h2_pre, 0)
        logits = h2 @ W3 + b3
        # stable softmax
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        if training:
            return probs, h1, h2, h2_pre, a1
        return probs

    def backward(Zb, yb, probs, h1, h2, h2_pre, a1):
        g_logits = softmax_cross_entropy_grad(probs, yb)  # (B, C)
        g_W3 = h2.T @ g_logits + L2 * W3
        g_b3 = g_logits.sum(0)
        g_h2 = g_logits @ W3.T
        # ReLU on h2_pre
        g_h2_pre = g_h2 * (h2_pre > 0)
        # split to a2 and a_res
        g_a2 = g_h2_pre
        g_a_res = g_h2_pre
        g_W2 = h1.T @ g_a2 + L2 * W2
        g_b2 = g_a2.sum(0)
        g_W_res = h1.T @ g_a_res + L2 * W_res
        g_b_res = g_a_res.sum(0)
        g_h1 = g_a2 @ W2.T + g_a_res @ W_res.T
        # ReLU on a1
        g_a1 = g_h1 * (a1 > 0)
        g_W1 = Zb.T @ g_a1 + L2 * W1
        g_b1 = g_a1.sum(0)
        return [g_W1, g_b1, g_W2, g_b2, g_W_res, g_b_res, g_W3, g_b3]

    t = 0
    best_acc = -1.0
    best_epoch = 0
    best_params = None
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))
    for epoch in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            Zb, yb = Z_tr[idx], y_tr[idx]
            probs, h1, h2, h2_pre, a1 = forward(Zb)
            grads = backward(Zb, yb, probs, h1, h2, h2_pre, a1)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # evaluate on tune
        probs_tune = forward(Z_tune, training=False)
        pred_tune = probs_tune.argmax(axis=1)
        acc = (pred_tune == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]

    # retrain on all data for best_epoch+1 epochs
    if best_params is not None:
        params = best_params
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0
        for epoch in range(best_epoch + 1):
            order = rng.permutation(n)
            for s in range(0, n, BATCH):
                idx = order[s:s + BATCH]
                Zb, yb = Z[idx], y[idx]
                probs, h1, h2, h2_pre, a1 = forward(Zb)
                grads = backward(Zb, yb, probs, h1, h2, h2_pre, a1)
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m, v = state[i]
                    m *= 0.9; m += 0.1 * gr
                    v *= 0.999; v += 0.001 * gr * gr
                    m_hat = m / (1 - 0.9 ** t)
                    v_hat = v / (1 - 0.999 ** t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    W1, b1, W2, b2, W_res, b_res, W3, b3 = params

    # build per-byte tables for first layer: T[j][byte] = E_j[byte] @ W1[offset_j:offset_j+V_j]
    T = []
    for j, (off_start, off_end) in enumerate(offsets):
        W1_slice = W1[off_start:off_end]  # (V_j, H1)
        T_j = encoders[j] @ W1_slice  # (256, H1)
        T.append(T_j.astype(np.float32))
    T = np.stack(T)  # (d, 256, H1)

    # write weights.bin
    # magic: 0x4D4C5052 ('R' 'P' 'L' 'M' in little-endian? Actually 'MLPR' -> 0x52504C4D? Let's use 0x4D4C5052)
    magic = 0x4D4C5052
    header = struct.pack("<5i", magic, d, H1, H2, C)
    # T: d * 256 * H1 floats
    # then b1 (H1), W2 (H1*H2), b2 (H2), W_res (H1*H2), b_res (H2), W3 (H2*C), b3 (C)
    body = (
        T.astype("<f4").tobytes() +
        b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() +
        b2.astype("<f4").tobytes() +
        W_res.astype("<f4").tobytes() +
        b_res.astype("<f4").tobytes() +
        W3.astype("<f4").tobytes() +
        b3.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Residual two-hidden-layer MLP with per-byte first-layer tables.
 * ./infer weights.bin in.rec N
 * Each input record: 16 bytes. Output: 1 byte (class index 0..64). */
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
    if (nw < 20 || hd[0] != 0x4D4C5052) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * H1 + H1 + 2L * H1 * H2 + 2L * H2 + (long)H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *b1 = T + (long)d * 256 * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W_res = b2 + H2;
    const float *b_res = W_res + (long)H1 * H2;
    const float *W3 = b_res + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc1 = malloc(sizeof(float) * H1);
    float *h1 = malloc(sizeof(float) * H1);
    float *acc2 = malloc(sizeof(float) * H2);
    float *acc_res = malloc(sizeof(float) * H2);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* first layer: table lookup sum */
        for (int u = 0; u < H1; u++) acc1[u] = b1[u];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H1;
            for (int u = 0; u < H1; u++) acc1[u] += t[u];
        }
        /* ReLU -> h1 */
        for (int u = 0; u < H1; u++) h1[u] = acc1[u] > 0.0f ? acc1[u] : 0.0f;

        /* second layer main branch */
        for (int v = 0; v < H2; v++) acc2[v] = b2[v];
        for (int u = 0; u < H1; u++) {
            float hu = h1[u];
            if (hu == 0.0f) continue;
            const float *w = W2 + (long)u * H2;
            for (int v = 0; v < H2; v++) acc2[v] += hu * w[v];
        }

        /* residual branch */
        for (int v = 0; v < H2; v++) acc_res[v] = b_res[v];
        for (int u = 0; u < H1; u++) {
            float hu = h1[u];
            if (hu == 0.0f) continue;
            const float *w = W_res + (long)u * H2;
            for (int v = 0; v < H2; v++) acc_res[v] += hu * w[v];
        }

        /* add and ReLU -> h2 */
        for (int v = 0; v < H2; v++) {
            float sum = acc2[v] + acc_res[v];
            h2[v] = sum > 0.0f ? sum : 0.0f;
        }

        /* output layer */
        for (int c = 0; c < C; c++) logits[c] = b3[c];
        for (int v = 0; v < H2; v++) {
            float hv = h2[v];
            if (hv == 0.0f) continue;
            const float *w = W3 + (long)v * C;
            for (int c = 0; c < C; c++) logits[c] += hv * w[c];
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```