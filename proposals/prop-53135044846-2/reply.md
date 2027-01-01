```hypothesis
Family: label-cnn1d (1D convolution + global max pooling + linear). Anomalies (spike, level shift, frequency change) are local or global temporal patterns; a single conv layer with width-3 kernels captures translation-invariant features (sharp derivatives, sustained offsets, period changes). Global max pooling aggregates over the 64-step window, yielding 8 features for a tiny linear head. Model has ~178 parameters (including per-position normalization), inference ~2k FLOPs/item. If dev accuracy does not exceed label-linear by ≥1% the family does not justify its complexity.
```

```python
"""label-cnn1d: 1D CNN (8 filters, kernel 3, padding 1, ReLU) + global max pool + linear.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x434E4E31, d=64, C=2, F=8, K=3; float32 mean[64], std[64],
conv_w[8][3], conv_b[8], fc_w[2][8], fc_b[2]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-3, 1e-4, 64, 600000, 100
F, K = 8, 3          # filters, kernel size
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
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # per-position z-score on full train (as in label-linear)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd

    # split: last 20% validation (card order)
    val_n = int(n * VAL_FRAC)
    tr_n = n - val_n
    Xtr, ytr = Xn[:tr_n], y[:tr_n]
    Xval, yval = Xn[tr_n:], y[tr_n:]

    # init conv: (F, 1, K) -> (F, K)
    scale = math.sqrt(6.0 / K)
    conv_w = (rng.uniform(-1, 1, (F, K)) * scale).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # init fc: (C, F)
    scale2 = math.sqrt(6.0 / F)
    fc_w = (rng.uniform(-1, 1, (C, F)) * scale2).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x):          # x: (B, d)
        # conv1d padding=1, stride=1
        B = x.shape[0]
        xpad = np.pad(x, ((0, 0), (1, 1)), mode='constant')   # (B, d+2)
        # im2col: (B, d, K)
        col = np.lib.stride_tricks.sliding_window_view(xpad, K, axis=1)  # (B, d, K)
        # conv: (B, d, F)
        h = np.einsum('bdk,fk->bdf', col, conv_w) + conv_b
        h = np.maximum(h, 0)                       # ReLU
        # global max pool over time: (B, F)
        h = h.max(axis=1)
        # fc
        logits = h @ fc_w.T + fc_b
        return logits, h

    def loss_grad(logits, yb):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return probs / B

    best_val = 0.0
    best_params = None
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / tr_n))
    for ep in range(epochs):
        order = rng.permutation(tr_n)
        for s in range(0, tr_n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xtr[idx], ytr[idx]
            logits, h = forward(xb)
            g = loss_grad(logits, yb)                    # (B, C)
            # fc grads
            g_fc_w = g.T @ h + L2 * fc_w
            g_fc_b = g.sum(axis=0)
            # backprop through pool: need mask of max positions
            # recompute h_prepool to get mask
            xpad = np.pad(xb, ((0, 0), (1, 1)), mode='constant')
            col = np.lib.stride_tricks.sliding_window_view(xpad, K, axis=1)
            h_pre = np.einsum('bdk,fk->bdf', col, conv_w) + conv_b
            mask = (h_pre == h[:, None, :])              # (B, d, F)
            # gradient wrt h_pre: (B, d, F)
            gh_pre = mask * (g @ fc_w)[:, None, :]       # broadcast
            gh_pre[h_pre <= 0] = 0.0                     # ReLU grad
            # conv grads
            g_conv_w = np.einsum('bdk,bdf->fk', col, gh_pre) + L2 * conv_w
            g_conv_b = gh_pre.sum(axis=(0, 1))
            grads = [g_conv_w, g_conv_b, g_fc_w, g_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation accuracy
        val_logits, _ = forward(Xval)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == yval).mean()
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]

    # retrain on full train with best early-stopped params? Simpler: use best_params.
    conv_w, conv_b, fc_w, fc_b = best_params

    # export weights.bin
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<6I", magic, d, C, F, K, 0)  # last 0 reserved
    blob = header
    blob += mu.astype("<f4").tobytes()
    blob += sd.astype("<f4").tobytes()
    blob += conv_w.astype("<f4").tobytes()
    blob += conv_b.astype("<f4").tobytes()
    blob += fc_w.astype("<f4").tobytes()
    blob += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic 0x434E4E31, d, C, F, K, _; float32 mean[d], std[d],
 * conv_w[F][K], conv_b[F], fc_w[C][F], fc_b[C]. */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 24 + 4L * (2*d + F*K + F + C*F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *mean = p; p += d;
    const float *std  = p; p += d;
    const float *conv_w = p; p += F * K;
    const float *conv_b = p; p += F;
    const float *fc_w = p; p += C * F;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_buf = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) {
            float v = (float)xi[j];
            in_buf[j] = (v - mean[j]) / std[j];
        }
        // conv1d padding=1, stride=1, kernel=3
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1; // padding 1
                    float xv = (idx >= 0 && idx < d) ? in_buf[idx] : 0.0f;
                    sum += xv * conv_w[f * K + kk];
                }
                conv_out[t * F + f] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }
        // global max pool
        for (int f = 0; f < F; f++) {
            float m = conv_out[f];
            for (int t = 1; t < d; t++) {
                float v = conv_out[t * F + f];
                if (v > m) m = v;
            }
            pool_out[f] = m;
        }
        // fc
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * fc_w[c * F + f];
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