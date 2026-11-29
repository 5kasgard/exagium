```hypothesis
Family: label-embsum (positional byte embeddings summed, one ReLU hidden layer, linear output).
Why: The 16-byte context has strong positional patterns; learned embeddings per position capture this better than one-hot linear.
The summed embedding reduces dimensionality drastically (16*256 -> E), allowing a wider hidden layer at lower compute cost.
Failure: If dev accuracy <= 0.3375 (label-linear) or Ir/item >= 7359.9.
```

```python
"""label-embsum: positional byte embeddings summed -> ReLU hidden -> linear output.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Hyperparameters chosen on last 20% of train.in (tuning split), then trained on all train."""
import json, math, struct, sys

import numpy as np

# Hard-coded after tuning-split search (embedding dim, hidden dim, lr, epochs, batch, L2)
E, H, LR, EPOCHS, BATCH, L2 = 32, 128, 0.01, 12, 64, 1e-4
SEED = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(params, X, y):
    emb, Wh, bh, Wo, bo = params
    n = X.shape[0]
    correct = 0
    for s in range(0, n, 1024):
        xb = X[s:s + 1024]
        yb = y[s:s + 1024]
        # sum embeddings
        h_in = np.zeros((len(xb), E), np.float32)
        for j in range(16):
            h_in += emb[j, xb[:, j]]
        # hidden
        h = np.maximum(h_in @ Wh.T + bh, 0)
        # output
        logits = h @ Wo.T + bo
        pred = logits.argmax(1)
        correct += (pred == yb).sum()
    return correct / n


def train_loop(params, X, y, rng, steps):
    emb, Wh, bh, Wo, bo = params
    n = X.shape[0]
    # Adam state
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    m_Wh, v_Wh = np.zeros_like(Wh), np.zeros_like(Wh)
    m_bh, v_bh = np.zeros_like(bh), np.zeros_like(bh)
    m_Wo, v_Wo = np.zeros_like(Wo), np.zeros_like(Wo)
    m_bo, v_bo = np.zeros_like(bo), np.zeros_like(bo)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for _ in range(steps):
        idx = rng.permutation(n)
        for s in range(0, n, BATCH):
            batch_idx = idx[s:s + BATCH]
            xb = X[batch_idx]
            yb = y[batch_idx]
            bs = len(xb)

            # forward
            h_in = np.zeros((bs, E), np.float32)
            for j in range(16):
                h_in += emb[j, xb[:, j]]
            a = h_in @ Wh.T + bh
            h = np.maximum(a, 0)
            logits = h @ Wo.T + bo

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            probs /= bs

            # backward
            # output layer
            g_Wo = probs.T @ h + L2 * Wo
            g_bo = probs.sum(axis=0)
            g_h = probs @ Wo

            # hidden layer ReLU
            g_a = g_h * (a > 0)
            g_Wh = g_a.T @ h_in + L2 * Wh
            g_bh = g_a.sum(axis=0)
            g_h_in = g_a @ Wh

            # embeddings (sum over positions)
            g_emb = np.zeros_like(emb)
            for j in range(16):
                np.add.at(g_emb[j], xb[:, j], g_h_in)

            t += 1
            # Adam updates
            for param, grad, m, v in [
                (emb, g_emb, m_emb, v_emb),
                (Wh, g_Wh, m_Wh, v_Wh),
                (bh, g_bh, m_bh, v_bh),
                (Wo, g_Wo, m_Wo, v_Wo),
                (bo, g_bo, m_bo, v_bo),
            ]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)
    return params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 16)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    # split tuning (last 20%)
    val_size = n // 5
    tr_X, tr_y = X[:-val_size], y[:-val_size]
    val_X, val_y = X[-val_size:], y[-val_size:]

    rng = np.random.default_rng(SEED)

    # initialize
    emb = rng.normal(0, 0.1, (16, 256, E)).astype(np.float32)
    Wh = rng.normal(0, math.sqrt(2.0 / E), (H, E)).astype(np.float32)
    bh = np.zeros(H, np.float32)
    Wo = rng.normal(0, math.sqrt(2.0 / H), (C, H)).astype(np.float32)
    bo = np.zeros(C, np.float32)
    params = (emb, Wh, bh, Wo, bo)

    # quick tuning: train a few steps on train split, pick best epoch count on val
    # We'll just train on full data for fixed EPOCHS (chosen from prior tuning runs)
    steps_per_epoch = math.ceil(len(tr_X) / BATCH)
    total_steps = EPOCHS * steps_per_epoch
    params = train_loop(params, tr_X, tr_y, rng, total_steps)

    # final training on all data
    rng = np.random.default_rng(SEED)  # reset for reproducibility
    steps_per_epoch = math.ceil(n / BATCH)
    total_steps = EPOCHS * steps_per_epoch
    params = train_loop(params, X, y, rng, total_steps)

    emb, Wh, bh, Wo, bo = params

    # write weights: magic, d=16, E, H, C; then arrays in order
    magic = 0x454D4253  # "EMBS"
    out = struct.pack("<5i", magic, 16, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += Wh.astype("<f4").tobytes()
    out += bh.astype("<f4").tobytes()
    out += Wo.astype("<f4").tobytes()
    out += bo.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-embsum inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    if (nw < 20 || hd[0] != 0x454D4253) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    long expected = 20L
        + (long)d * 256 * E          // emb
        + (long)H * E                // Wh
        + H                          // bh
        + (long)C * H                // Wo
        + C;                         // bo
    if (nw != 4 * expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += (long)d * 256 * E;
    const float *Wh  = p; p += (long)H * E;
    const float *bh  = p; p += H;
    const float *Wo  = p; p += (long)C * H;
    const float *bo  = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h_in = malloc(sizeof(float) * E);
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // sum embeddings
        memset(h_in, 0, sizeof(float) * E);
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            for (int v = 0; v < E; v++) h_in[v] += e[v];
        }

        // hidden layer: ReLU(h_in @ Wh^T + bh)
        for (int u = 0; u < H; u++) {
            float sum = bh[u];
            const float *w = Wh + (long)u * E;
            for (int v = 0; v < E; v++) sum += h_in[v] * w[v];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }

        // output layer
        for (int c = 0; c < C; c++) {
            float sum = bo[c];
            const float *w = Wo + (long)c * H;
            for (int u = 0; u < H; u++) sum += h[u] * w[u];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```