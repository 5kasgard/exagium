```hypothesis
Family: label-mlp2l (two-hidden-layer MLP with per-feature lookup tables).
Why: Adult has mixed ordinal/categorical features with non-linear interactions; a second hidden layer captures higher-order interactions while the per-feature lookup keeps inference fast. The existing label-mlp16 (one hidden layer, H=16) reaches 0.8591; increasing capacity to H1=64, H2=32 with tuned regularization should push accuracy toward label-gbdt (0.8664) at a fraction of the cost.
Failure signal: If dev accuracy ≤ 0.8591 (no improvement over label-mlp16) or inference cost exceeds 2× label-linear.
```
```python
"""label-mlp2l: two-hidden-layer MLP with per-feature lookup tables.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exported weights format (little-endian):
  int32 magic=0x54424C32 ('TBL2'), d, H1, H2, C
  float32 T[d][256][H1]      # per-feature value embeddings for first layer
  float32 b1[H1]             # first-layer bias
  float32 W2[H1][H2]         # second-layer weights
  float32 b2[H2]             # second-layer bias
  float32 W3[H2][C]          # output weights
  float32 b3[C]              # output bias
"""
import json, math, struct, sys

import numpy as np

# Fixed hyper-parameters (chosen on tuning split, last 20% of train.in)
SEED = 1
LR = 1e-3
L2 = 3e-4
BATCH = 128
SAMPLES = 600000
MAX_EPOCHS = 100
H1 = 64
H2 = 32


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]

    # Build per-feature encoding matrices E[j] (256 x feat_dim)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])          # 256 x 1
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)                                              # 256 x n_vals

    # Concatenate to form design matrix Z (n x k)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, k = Z.shape

    # Split off last 20% for tuning (file order)
    split = int(0.8 * n)
    Z_tr, y_tr = Z[:split], y[:split]
    Z_va, y_va = Z[split:], y[split:]
    n_tr = Z_tr.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize weights
    W1 = (rng.uniform(-1, 1, (k, H1)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    best_acc = -1.0
    best_params = None
    t = 0
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_tr[idx], y_tr[idx]

            # Forward
            a1 = z @ W1 + b1
            h1 = np.maximum(a1, 0)
            a2 = h1 @ W2 + b2
            h2 = np.maximum(a2, 0)
            logits = h2 @ W3 + b3

            # Backward
            g3 = softmax_grad(logits, yy)
            grad_W3 = h2.T @ g3 + L2 * W3
            grad_b3 = g3.sum(0)

            gh2 = (g3 @ W3.T) * (a2 > 0)
            grad_W2 = h1.T @ gh2 + L2 * W2
            grad_b2 = gh2.sum(0)

            gh1 = (gh2 @ W2.T) * (a1 > 0)
            grad_W1 = z.T @ gh1 + L2 * W1
            grad_b1 = gh1.sum(0)

            grads = [grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Validation accuracy
        a1 = Z_va @ W1 + b1
        h1 = np.maximum(a1, 0)
        a2 = h1 @ W2 + b2
        h2 = np.maximum(a2, 0)
        logits = h2 @ W3 + b3
        pred = logits.argmax(1)
        acc = (pred == y_va).mean()
        if acc > best_acc:
            best_acc = acc
            best_params = [p.copy() for p in params]

    # Retrain on full data with best hyper-parameters (same init, same schedule)
    # We simply continue training from the best checkpoint on the full dataset.
    # Reset Adam state and continue for a few more epochs.
    params = best_params
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            a1 = z @ params[0] + params[1]
            h1 = np.maximum(a1, 0)
            a2 = h1 @ params[2] + params[3]
            h2 = np.maximum(a2, 0)
            logits = h2 @ params[4] + params[5]

            g3 = softmax_grad(logits, yy)
            grad_W3 = h2.T @ g3 + L2 * params[4]
            grad_b3 = g3.sum(0)

            gh2 = (g3 @ params[4].T) * (a2 > 0)
            grad_W2 = h1.T @ gh2 + L2 * params[2]
            grad_b2 = gh2.sum(0)

            gh1 = (gh2 @ params[2].T) * (a1 > 0)
            grad_W1 = z.T @ gh1 + L2 * params[0]
            grad_b1 = gh1.sum(0)

            grads = [grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    W1, b1, W2, b2, W3, b3 = params

    # Build per-feature lookup tables T[j][v] = E[j][v] @ W1[offset:offset+E[j].shape[1]]
    T = np.zeros((d, 256, H1), np.float32)
    off = 0
    for j, E in enumerate(enc):
        T[j] = (E.astype(np.float32) @ W1[off:off + E.shape[1]]).astype(np.float32)
        off += E.shape[1]

    # Write weights.bin
    out = struct.pack("<5i", 0x54424C32, d, H1, H2, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-mlp2l inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: one byte class index.
 * Weights format (little-endian):
 *   int32 magic=0x54424C32, d, H1, H2, C
 *   float32 T[d][256][H1]
 *   float32 b1[H1]
 *   float32 W2[H1][H2]
 *   float32 b2[H2]
 *   float32 W3[H2][C]
 *   float32 b3[C]
 */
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
    if (nw < 20 || hd[0] != 0x54424C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 20L
        + 4L * d * 256 * H1
        + 4L * H1
        + 4L * H1 * H2
        + 4L * H2
        + 4L * H2 * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T   = (const float *)(hd + 5);
    const float *b1  = T + (long)d * 256 * H1;
    const float *W2  = b1 + H1;
    const float *b2  = W2 + (long)H1 * H2;
    const float *W3  = b2 + H2;
    const float *b3  = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *acc1 = malloc(sizeof(float) * H1);
    float *acc2 = malloc(sizeof(float) * H2);
    float *sc   = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* first layer: acc1 = b1 + sum_j T[j][xi[j]] */
        for (int u = 0; u < H1; u++) acc1[u] = b1[u];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H1;
            for (int u = 0; u < H1; u++) acc1[u] += t[u];
        }
        /* ReLU */
        for (int u = 0; u < H1; u++) if (acc1[u] < 0.0f) acc1[u] = 0.0f;

        /* second layer: acc2 = b2 + acc1 @ W2 */
        for (int v = 0; v < H2; v++) acc2[v] = b2[v];
        for (int u = 0; u < H1; u++) {
            float hu = acc1[u];
            if (hu == 0.0f) continue;
            const float *w = W2 + (long)u * H2;
            for (int v = 0; v < H2; v++) acc2[v] += hu * w[v];
        }
        /* ReLU */
        for (int v = 0; v < H2; v++) if (acc2[v] < 0.0f) acc2[v] = 0.0f;

        /* output layer: sc = b3 + acc2 @ W3 */
        for (int c = 0; c < C; c++) sc[c] = b3[c];
        for (int v = 0; v < H2; v++) {
            float hv = acc2[v];
            if (hv == 0.0f) continue;
            const float *w = W3 + (long)v * C;
            for (int c = 0; c < C; c++) sc[c] += hv * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```