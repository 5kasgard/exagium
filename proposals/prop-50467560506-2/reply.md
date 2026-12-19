```hypothesis
Family: label-conv1d — a tiny 1D CNN (8 filters, kernel 3, ReLU, global max-pool, linear head).
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) that a linear model
      cannot capture well. A small convolutional layer learns shift-invariant detectors for these
      patterns at very low inference cost (≈ 8·3·64 ≈ 1.5k multiply-adds per window).
Failure signal: If dev accuracy does not beat label-linear by ≥1 % the extra complexity is not justified.
```

```python
"""label-conv1d: 1D convolutional anomaly detector for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports: magic 0x434F4E56, d, F, K, C; float32 mean[d], std[d],
         conv_w[F][K], conv_b[F], lin_w[F][C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
F, K = 8, 3          # 8 filters, kernel size 3
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 50
VAL_FRAC = 0.2       # last 20% for validation (card's tuning split)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X_bytes.shape[1], card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)
    n = X_bytes.shape[0]
    val_n = int(n * VAL_FRAC)
    tr_n = n - val_n
    # validation split is last 20% (file order)
    X_tr, X_val = X_bytes[:tr_n], X_bytes[tr_n:]
    y_tr, y_val = y[:tr_n], y[tr_n:]

    # per-position normalisation on training split
    mu = X_tr.mean(axis=0).astype(np.float32)
    sd = X_tr.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    def norm(X):
        return ((X.astype(np.float32) - mu) / sd)

    Z_tr = norm(X_tr)
    Z_val = norm(X_val)

    # model parameters
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    conv_b = np.zeros(F, np.float32)
    lin_w  = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    lin_b  = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    adam_m = [np.zeros_like(p) for p in params]
    adam_v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(Z):
        # Z: (n, d)
        n = Z.shape[0]
        # conv: (n, d, F) via im2col? small d=64, just loop
        # pad Z with zeros on both sides
        Zpad = np.pad(Z, ((0,0),(1,1)), mode='constant')  # (n, d+2)
        conv_out = np.zeros((n, d, F), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, :, f] += Zpad[:, k:k+d] * conv_w[f, k]
            conv_out[:, :, f] += conv_b[f]
        np.maximum(conv_out, 0, out=conv_out)  # ReLU
        pool = conv_out.max(axis=1)  # (n, F)
        logits = pool @ lin_w + lin_b  # (n, C)
        return logits, pool, conv_out

    def loss_grad(logits, y):
        # softmax cross-entropy gradient
        n = logits.shape[0]
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(n), y] -= 1.0
        return probs / n  # dL/dlogits

    best_val_acc = -1.0
    best_params = None

    for epoch in range(EPOCHS):
        order = rng.permutation(tr_n)
        for s in range(0, tr_n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z_tr[idx], y_tr[idx]
            logits, pool, conv_out = forward(z)
            g_logits = loss_grad(logits, yy)  # (B, C)

            # gradients
            g_lin_w = pool.T @ g_logits + L2 * lin_w
            g_lin_b = g_logits.sum(axis=0)
            g_pool = g_logits @ lin_w.T  # (B, F)

            # ReLU backprop
            g_conv = np.zeros_like(conv_out)
            for i in range(len(idx)):
                for f in range(F):
                    pos = conv_out[i, :, f].argmax()
                    g_conv[i, pos, f] = g_pool[i, f]

            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                for k in range(K):
                    g_conv_w[f, k] = (Zpad[idx, k:k+d] * g_conv[:, :, f]).sum() + L2 * conv_w[f, k]
                g_conv_b[f] = g_conv[:, :, f].sum()

            grads = [g_conv_w, g_conv_b, g_lin_w, g_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = adam_m[i], adam_v[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation accuracy
        val_logits, _, _ = forward(Z_val)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    # retrain on full data with best params? Just use best_params (they were trained on full data up to best epoch).
    conv_w, conv_b, lin_w, lin_b = best_params

    # export
    magic = 0x434F4E56  # 'CONV'
    out = struct.pack("<5i", magic, d, F, K, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic 0x434F4E56, int32 d, F, K, C; float32 mean[d], std[d],
 *                 conv_w[F][K], conv_b[F], lin_w[F][C], lin_b[C]. */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }

    // expected size: 5*4 + 2*d*4 + F*K*4 + F*4 + F*C*4 + C*4
    long expected = 20L + 2L*d*4 + (long)F*K*4 + (long)F*4 + (long)F*C*4 + (long)C*4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *lin_w  = conv_b + F;
    const float *lin_b  = lin_w  + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(d * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalise
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv + ReLU + global max pool
        for (int f = 0; f < F; f++) pool[f] = -INFINITY;
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - 1; // kernel centered, padding=1
                    float val = (idx >= 0 && idx < d) ? norm[idx] : 0.0f;
                    sum += val * conv_w[(long)f * K + kk];
                }
                if (sum > 0 && sum > pool[f]) pool[f] = sum;
            }
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * lin_w[(long)f * C + c];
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