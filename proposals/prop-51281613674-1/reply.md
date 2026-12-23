```hypothesis
Family: label-cnn1d. A 1D convolution (8 filters, kernel 5) on per-position z-scored bytes captures local temporal patterns (spikes, level shifts, frequency changes) that a linear model misses. Global max pooling + tiny linear head adds minimal parameters (~200). Expect dev accuracy > label-linear (0.90+) with <2x inference cost. Fails if accuracy ≤ label-linear or instructions/item > 2× label-linear.
```
```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position z-score -> Conv1D (F=8, K=5, valid) -> ReLU -> GlobalMaxPool -> Linear (C=2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
K = 5          # kernel size
F = 8          # number of filters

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
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]

    # per-position z-score
    rng = np.random.default_rng(SEED)
    mean = X.mean(axis=0).astype(np.float64)
    std = X.std(axis=0).astype(np.float64)
    std[std == 0] = 1.0
    # lookup table T[j, b] = (b - mean[j]) / std[j]
    T = ((np.arange(256, dtype=np.float64)[None, :] - mean[:, None]) / std[:, None]).astype(np.float32)  # (d, 256)

    # normalized training data
    X_norm = T[np.arange(d), X.T].T  # (n, d)

    # weights
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w   = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b   = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    T_conv = d - K + 1  # number of valid positions

    def forward(Xb):
        # Xb: (B, d)
        B = Xb.shape[0]
        # im2col: (B, T_conv, K)
        X_col = np.lib.stride_tricks.sliding_window_view(Xb, K, axis=1)  # (B, T_conv, K)
        # conv: (B, T_conv, F)
        out = np.einsum('btk,fk->btf', X_col, conv_w) + conv_b
        h = np.maximum(out, 0)
        pool = np.max(h, axis=1)          # (B, F)
        argmax = np.argmax(h, axis=1)     # (B, F)
        logits = pool @ fc_w + fc_b       # (B, C)
        return logits, pool, argmax, out, X_col

    def loss_grad(logits, yb):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return probs / B  # dlogits

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_norm[idx], y[idx]
            logits, pool, argmax, out, X_col = forward(Xb)
            dlogits = loss_grad(logits, yb)

            # fc gradients
            dfc_w = pool.T @ dlogits + L2 * fc_w
            dfc_b = dlogits.sum(axis=0)
            dpool = dlogits @ fc_w.T  # (B, F)

            # maxpool backprop
            dh = np.zeros_like(out)
            B = Xb.shape[0]
            for b in range(B):
                for f in range(F):
                    dh[b, argmax[b, f], f] = dpool[b, f]

            # ReLU backprop
            dout = dh * (out > 0)

            # conv gradients
            dconv_w = np.einsum('btf,btk->fk', dout, X_col) + L2 * conv_w
            dconv_b = dout.sum(axis=(0, 1))

            # input gradients (not needed for weight update but required for completeness if we had more layers)
            # dx_col = np.einsum('btf,fk->btk', dout, conv_w)  # (B, T_conv, K)
            # We don't need dx for this model.

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # magic, d, K, F, C
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, K, F, C)
    # T: (d, 256) float32 row-major
    body = T.astype("<f4").tobytes()
    body += conv_w.astype("<f4").tobytes()
    body += conv_b.astype("<f4").tobytes()
    body += fc_w.astype("<f4").tobytes()
    body += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 5 || F != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int T_conv = d - K + 1;  // 60
    long expected = 20L + 4L * ((long)d * 256 + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *conv_w = T + (long)d * 256;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(sizeof(float) * d);
    float *out_conv = malloc(sizeof(float) * T_conv * F);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) x_norm[j] = T[j * 256 + xi[j]];

        // conv1d valid + ReLU
        for (int f = 0; f < F; f++) {
            float bias = conv_b[f];
            const float *wf = conv_w + f * K;
            for (int t = 0; t < T_conv; t++) {
                float acc = bias;
                for (int kk = 0; kk < K; kk++) acc += x_norm[t + kk] * wf[kk];
                out_conv[t * F + f] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // global max pooling
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int t = 0; t < T_conv; t++) {
                float v = out_conv[t * F + f];
                if (v > mx) mx = v;
            }
            pool[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < F; f++) acc += pool[f] * fc_w[f * C + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```