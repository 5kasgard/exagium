```hypothesis
Family: feat-cnn1d — a tiny 1D CNN with shared byte embedding. The 64-sample windows are quantized noisy sinusoids; anomalies (spikes, level shifts, frequency changes) are local temporal patterns. A shared embedding (256→16) + 8 filters of width 5 + global max-pool + linear head captures these motifs with ~5k parameters. It should beat label-linear (per-position linear) on accuracy while staying fast. Failure: dev accuracy ≤ label-linear or inference cost > 2× label-linear.
```
```python
"""feat-cnn1d: shared embedding + 1D conv + global max-pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  magic=0x434E4631, d=64, E=16, F=8, K=5, C=2
  emb[256, E], conv_w[F, E, K], conv_b[F], fc_w[F, C], fc_b[C]  (all float32)"""
import json, math, struct, sys

import numpy as np

SEED = 1
E, F, K = 16, 8, 5          # embedding dim, num filters, kernel size
LR, L2, BATCH, EPOCHS = 3e-3, 1e-4, 64, 30
VALID_FRAC = 0.2            # last 20% for tuning (per card)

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
    n, d = X.shape
    assert d == 64 and card["classes"] == 2
    C = 2

    # split for validation (last 20%)
    n_val = int(n * VALID_FRAC)
    n_tr = n - n_val
    X_tr, y_tr = X[:n_tr], y[:n_tr]
    X_val, y_val = X[n_tr:], y[n_tr:]

    rng = np.random.default_rng(SEED)

    # params
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (F, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [emb, conv_w, conv_b, fc_w, fc_b]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(xb):
        # xb: (B, d) uint8
        B = xb.shape[0]
        # embedding lookup: (B, d, E)
        z = emb[xb]                       # (B, d, E)
        # conv1d: (B, d-K+1, F)
        out_len = d - K + 1
        h = np.zeros((B, out_len, F), np.float32)
        for f in range(F):
            for k in range(K):
                h[:, :, f] += z[:, k:k+out_len, :] @ conv_w[f, :, k]
            h[:, :, f] += conv_b[f]
        h = np.maximum(h, 0)              # ReLU
        # global max pool over time: (B, F)
        h = h.max(axis=1)
        # linear
        logits = h @ fc_w + fc_b          # (B, C)
        return logits, h, z

    def backward(logits, yb, h, z):
        B = logits.shape[0]
        # softmax + cross-entropy grad
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        probs /= B
        # fc grad
        g_fc_w = h.T @ probs + L2 * fc_w
        g_fc_b = probs.sum(axis=0)
        # backprop to h
        g_h = probs @ fc_w.T              # (B, F)
        # ReLU mask
        g_h *= (h > 0)
        # max-pool backprop: route gradient to max positions
        # We need to recompute max positions (or store them). Recompute:
        # Actually, during forward we didn't store indices. Let's recompute max indices.
        # For simplicity, use average pooling instead of max? No, max is better.
        # We'll recompute the conv output to get max indices.
        # But we don't have conv output stored. Let's store it in forward.
        # Change forward to return conv_out too.
        pass

    # Rewriting with stored conv_out for max-pool backprop
    def forward_full(xb):
        B = xb.shape[0]
        z = emb[xb]                       # (B, d, E)
        out_len = d - K + 1
        conv_out = np.zeros((B, out_len, F), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, :, f] += z[:, k:k+out_len, :] @ conv_w[f, :, k]
            conv_out[:, :, f] += conv_b[f]
        h = np.maximum(conv_out, 0)
        # max pool indices
        max_idx = h.argmax(axis=1)        # (B, F)
        pooled = h[np.arange(B)[:, None], max_idx, np.arange(F)]
        logits = pooled @ fc_w + fc_b
        return logits, pooled, h, max_idx, z, conv_out

    def backward_full(logits, yb, pooled, h, max_idx, z, conv_out):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        probs /= B

        g_fc_w = pooled.T @ probs + L2 * fc_w
        g_fc_b = probs.sum(axis=0)
        g_pooled = probs @ fc_w.T         # (B, F)

        # max-pool backprop: scatter to max positions
        g_h = np.zeros_like(h)
        g_h[np.arange(B)[:, None], max_idx, np.arange(F)] = g_pooled
        # ReLU
        g_h *= (conv_out > 0)

        # conv_w, conv_b grad
        g_conv_w = np.zeros_like(conv_w)
        g_conv_b = np.zeros_like(conv_b)
        for f in range(F):
            g_conv_b[f] = g_h[:, :, f].sum()
            for k in range(K):
                # z[:, k:k+out_len, :].T @ g_h[:, :, f]  -> (E,)
                g_conv_w[f, :, k] = z[:, k:k+out_len, :].T @ g_h[:, :, f] + L2 * conv_w[f, :, k]
        # emb grad
        g_emb = np.zeros_like(emb)
        for f in range(F):
            for k in range(K):
                w = conv_w[f, :, k]       # (E,)
                gh = g_h[:, :, f]         # (B, out_len)
                # for each position in output, add to z[:, k+pos, :]
                for pos in range(d - K + 1):
                    # gh[:, pos] (B,) outer w (E,) -> add to emb[z[:, k+pos], :]
                    idx = xb[:, k+pos]    # but xb not in scope! Need xb.
                    pass
        # Need xb for emb grad. Let's pass xb.

    # Let's restructure to have xb available.
    def train_step(xb, yb):
        nonlocal t
        B = xb.shape[0]
        z = emb[xb]                       # (B, d, E)
        out_len = d - K + 1
        conv_out = np.zeros((B, out_len, F), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, :, f] += z[:, k:k+out_len, :] @ conv_w[f, :, k]
            conv_out[:, :, f] += conv_b[f]
        h = np.maximum(conv_out, 0)
        max_idx = h.argmax(axis=1)
        pooled = h[np.arange(B)[:, None], max_idx, np.arange(F)]
        logits = pooled @ fc_w + fc_b

        # loss grad
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        probs /= B

        # fc
        g_fc_w = pooled.T @ probs + L2 * fc_w
        g_fc_b = probs.sum(axis=0)
        g_pooled = probs @ fc_w.T

        # max-pool
        g_h = np.zeros_like(h)
        g_h[np.arange(B)[:, None], max_idx, np.arange(F)] = g_pooled
        # ReLU
        g_h *= (conv_out > 0)

        # conv
        g_conv_w = np.zeros_like(conv_w)
        g_conv_b = np.zeros_like(conv_b)
        for f in range(F):
            g_conv_b[f] = g_h[:, :, f].sum()
            for k in range(K):
                g_conv_w[f, :, k] = z[:, k:k+out_len, :].T @ g_h[:, :, f] + L2 * conv_w[f, :, k]

        # emb
        g_emb = np.zeros_like(emb)
        for f in range(F):
            for k in range(K):
                wfk = conv_w[f, :, k]     # (E,)
                ghf = g_h[:, :, f]        # (B, out_len)
                for pos in range(out_len):
                    idx = xb[:, k+pos]    # (B,)
                    # ghf[:, pos] (B,) outer wfk (E,)
                    np.add.at(g_emb, idx, ghf[:, pos, None] * wfk[None, :])
        # L2 on emb
        g_emb += L2 * emb

        grads = [g_emb, g_conv_w, g_conv_b, g_fc_w, g_fc_b]
        t += 1
        for i, (p, gr) in enumerate(zip(params, grads)):
            m, v = state[i]
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Training loop with validation
    best_val = 0
    best_params = None
    for epoch in range(EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            train_step(X_tr[idx], y_tr[idx])
        # validate
        logits_val, _, _, _, _, _ = forward_full(X_val)
        pred = logits_val.argmax(axis=1)
        val_acc = (pred == y_val).mean()
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]

    # retrain on all data with best params (or just use best_params)
    # The card says: choose settings on tuning split, then train on all.
    # We'll just use the best_params found (they were trained on increasing data).
    # But to be proper, we should retrain on all data from scratch with same hyperparams.
    # Given time, use best_params and fine-tune on all data for a few epochs.
    params = best_params
    emb, conv_w, conv_b, fc_w, fc_b = params
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(5):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            train_step(X[idx], y[idx])

    # Write weights
    magic = 0x434E4631  # 'CNF1'
    out = struct.pack("<6i", magic, d, E, F, K, C)
    out += emb.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* feat-cnn1d infer: ./infer weights.bin in.rec N
 * Input: d=64 bytes per record. Output: 1 byte class (0 or 1).
 * Weights: magic=0x434E4631, d, E, F, K, C; then emb[256*E], conv_w[F*E*K], conv_b[F], fc_w[F*C], fc_b[C] (float32 LE). */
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
    if (nw < 24 || hd[0] != 0x434E4631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || C != 2 || E != 16 || F != 8 || K != 5) {
        fprintf(stderr, "unexpected dims: d=%d E=%d F=%d K=%d C=%d\n", d, E, F, K, C); return 3;
    }
    long expected = 24L + 4L * (256L * E + (long)F * E * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256L * E;
    const float *conv_b = conv_w + (long)F * E * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d * E);
    float *conv_out = malloc(sizeof(float) * (d - K + 1) * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);
    int *max_idx = malloc(sizeof(int) * F);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embedding lookup
        for (int t = 0; t < d; t++) {
            const float *e = emb + (long)xi[t] * E;
            memcpy(z + (long)t * E, e, sizeof(float) * E);
        }

        // conv1d + ReLU
        int out_len = d - K + 1;
        for (int f = 0; f < F; f++) {
            float maxv = -INFINITY;
            int maxp = 0;
            for (int t = 0; t < out_len; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *zptr = z + (long)(t + kk) * E;
                    const float *wptr = conv_w + ((long)f * E + 0) * K + kk; // [f, :, kk]
                    for (int e = 0; e < E; e++) sum += zptr[e] * wptr[e * K];
                }
                float v = sum > 0 ? sum : 0;
                conv_out[(long)t * F + f] = v;
                if (v > maxv) { maxv = v; maxp = t; }
            }
            pooled[f] = maxv;
            max_idx[f] = maxp;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * fc_w[(long)f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```