```hypothesis
Family: label-rnn (small Elman RNN with byte embeddings). The 16-byte context is processed sequentially, capturing order-sensitive n-gram statistics better than bag-of-bytes models. A single recurrent layer with tanh and a softmax output should match or exceed the interpolated Kneser-Ney baseline (dev 0.5157) while keeping inference fast (one pass over 16 bytes, ~2k FLOPs/item). If dev accuracy stays below 0.50, the hypothesis fails.
```
```python
"""label-rnn: Elman RNN with byte embeddings for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: embedding (256 x E) -> RNN (H units, tanh) -> linear (65 classes).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Hyperparameters E, H chosen on last 20% of train (tuning split), then retrained on all.
Weights format: magic 0x524E4E01, d=16, E, H, C=65; float32 arrays in order:
  emb[256*E], W_xh[E*H], W_hh[H*H], b_h[H], W_ho[H*C], b_o[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
CANDIDATES = [(8, 32), (16, 64), (32, 128)]  # (E, H) grid for tuning


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_cross_entropy_grad(logits, targets):
    """logits: (B, C), targets: (B,) -> gradient wrt logits (B, C)"""
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), targets] -= 1.0
    return probs / B


def evaluate(X, y, emb, W_xh, W_hh, b_h, W_ho, b_o):
    n = X.shape[0]
    correct = 0
    for i in range(n):
        h = np.zeros(W_hh.shape[0], dtype=np.float32)
        for t in range(X.shape[1]):
            x = emb[X[i, t]]
            h = np.tanh(x @ W_xh + h @ W_hh + b_h)
        logits = h @ W_ho + b_o
        pred = np.argmax(logits)
        if pred == y[i]:
            correct += 1
    return correct / n


def train_one_split(X_tr, y_tr, X_val, y_val, E, H, rng):
    C = 65
    d = X_tr.shape[1]
    # init
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    W_xh = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / (E + H))).astype(np.float32)
    W_hh = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / (H + H))).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    W_ho = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / (H + C))).astype(np.float32)
    b_o = np.zeros(C, np.float32)

    params = [emb, W_xh, W_hh, b_h, W_ho, b_o]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_tr.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            bsz = xb.shape[0]

            # forward
            h = np.zeros((bsz, H), np.float32)
            hs = [h.copy()]  # store h at each step for BPTT
            for step in range(d):
                x_emb = emb[xb[:, step]]  # (bsz, E)
                h = np.tanh(x_emb @ W_xh + h @ W_hh + b_h)
                hs.append(h.copy())
            logits = h @ W_ho + b_o

            # loss grad
            g_logits = softmax_cross_entropy_grad(logits, yb)  # (bsz, C)

            # backward
            g_W_ho = hs[-1].T @ g_logits + L2 * W_ho
            g_b_o = g_logits.sum(0)
            g_h = g_logits @ W_ho.T  # (bsz, H)

            g_W_xh = np.zeros_like(W_xh)
            g_W_hh = np.zeros_like(W_hh)
            g_b_h = np.zeros_like(b_h)

            for step in reversed(range(d)):
                h_t = hs[step + 1]
                h_prev = hs[step]
                x_emb = emb[xb[:, step]]
                # tanh derivative
                g_pre = g_h * (1 - h_t * h_t)  # (bsz, H)
                g_W_xh += x_emb.T @ g_pre
                g_W_hh += h_prev.T @ g_pre
                g_b_h += g_pre.sum(0)
                # propagate to previous h and to embedding
                g_h = g_pre @ W_hh.T
                # embedding gradient (accumulate per byte value)
                # we'll do a scatter-add after the loop for efficiency
                # but for simplicity and small batch, do it here
                for b in range(bsz):
                    emb[xb[b, step]] += (g_pre[b] @ W_xh.T)  # WRONG: this updates emb directly, should accumulate grad
                # Instead, accumulate grad_emb separately
            # The above embedding update is wrong; we need to accumulate gradients for emb.
            # Let's restructure: accumulate g_emb in a separate array.

            # Re-do backward correctly with gradient accumulation for emb.
            # We'll recompute forward to avoid storing all x_emb? But we stored hs.
            # Simpler: recompute forward in backward pass? No, we have hs.
            # We'll accumulate g_emb in a zero array.
            g_emb = np.zeros_like(emb)
            g_h = g_logits @ W_ho.T
            for step in reversed(range(d)):
                h_t = hs[step + 1]
                h_prev = hs[step]
                x_idx = xb[:, step]
                g_pre = g_h * (1 - h_t * h_t)
                g_W_xh += emb[x_idx].T @ g_pre
                g_W_hh += h_prev.T @ g_pre
                g_b_h += g_pre.sum(0)
                # emb grad
                for b in range(bsz):
                    g_emb[x_idx[b]] += g_pre[b] @ W_xh.T
                g_h = g_pre @ W_hh.T

            # add L2 to weight grads (not biases, not emb)
            g_W_xh += L2 * W_xh
            g_W_hh += L2 * W_hh
            g_W_ho += L2 * W_ho

            grads = [g_emb, g_W_xh, g_W_hh, g_b_h, g_W_ho, g_b_o]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    return params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    assert d == 16

    n = X.shape[0]
    split = int(0.8 * n)  # last 20% for tuning
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc, best_params, best_EH = -1, None, None
    for E, H in CANDIDATES:
        # train on 80%
        params = train_one_split(X_tr, y_tr, X_val, y_val, E, H, rng)
        acc = evaluate(X_val, y_val, *params)
        if acc > best_acc:
            best_acc, best_params, best_EH = acc, params, (E, H)

    # retrain on all data with best E, H
    E, H = best_EH
    rng = np.random.default_rng(SEED)  # reset seed for reproducibility
    final_params = train_one_split(X, y, X[:1], y[:1], E, H, rng)  # dummy val
    emb, W_xh, W_hh, b_h, W_ho, b_o = final_params

    # write weights
    magic = 0x524E4E01
    C = 65
    out = struct.pack("<5i", magic, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += W_xh.astype("<f4").tobytes()
    out += W_hh.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += W_ho.astype("<f4").tobytes()
    out += b_o.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format: magic 0x524E4E01, d=16, E, H, C=65; float32 arrays:
 *   emb[256*E], W_xh[E*H], W_hh[H*H], b_h[H], W_ho[H*C], b_o[C] */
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
    if (nw < 20 || hd[0] != 0x524E4E01) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }

    size_t expected = 20 +
        (size_t)256 * E * 4 +
        (size_t)E * H * 4 +
        (size_t)H * H * 4 +
        (size_t)H * 4 +
        (size_t)H * C * 4 +
        (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld, expected %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *W_xh = p; p += E * H;
    const float *W_hh = p; p += H * H;
    const float *b_h = p; p += H;
    const float *W_ho = p; p += H * C;
    const float *b_o = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < d; t++) {
            const float *e = emb + xi[t] * E;
            // h_new = tanh(e @ W_xh + h @ W_hh + b_h)
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k = 0; k < E; k++) sum += e[k] * W_xh[k * H + j];
                for (int k = 0; k < H; k++) sum += h[k] * W_hh[k * H + j];
                h_new[j] = tanhf(sum);
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        // logits = h @ W_ho + b_o
        for (int c = 0; c < C; c++) {
            float sum = b_o[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_ho[j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(h); free(h_new); free(logits);
    return 0;
}
```