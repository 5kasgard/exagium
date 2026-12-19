```hypothesis
Family: label-conv1d (1D convolutional for fixed-size byte label tasks).
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns in the 64-sample windows. A 1D conv layer with small kernels (size 5) and 16 filters captures these local deviations better than per-position logistic regression, while global average pooling keeps parameters tiny (~66 KB). Inference cost is ~5k multiply-adds/item, still very fast.
Failure signal: If dev accuracy does not exceed label-linear by >1%, the quantized noise swamps the temporal signal and the extra complexity is not justified.
```

```python
"""label-conv1d: 1D conv + global avg pool + dense for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weight format: magic 0x434F4E56, version, d, C, F, K; float32 norm_table[d][256], conv_w[F][K], conv_b[F], dense_w[F][C], dense_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
F, K = 16, 5          # 16 filters, kernel size 5
PAD = K // 2          # padding=2 to keep length 64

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
    d, C = X.shape[1], card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # per-position normalization table for all 256 byte values
    mean = X.mean(axis=0).astype(np.float32)
    std  = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    norm_table = ((np.arange(256, dtype=np.float32)[:, None] - mean) / std).T   # (d, 256)

    # normalized training data (n, d)
    Z = norm_table[np.arange(d), X.T].T.astype(np.float32)

    # init weights
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    dense_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Z.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    # pre-padded Z for conv: (n, d + 2*pad)
    Zpad = np.pad(Z, ((0,0), (PAD, PAD)), mode='constant')

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z  = Z[idx]                 # (b, d)
            zp = Zpad[idx]              # (b, d+2*pad)
            yy = y[idx]

            # forward
            # conv: for each filter, sum over k
            conv_out = np.zeros((len(idx), d, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += zp[:, k:k+d] * conv_w[f, k]
                conv_out[:, :, f] += conv_b[f]
            h = np.maximum(conv_out, 0)                 # ReLU
            pool = h.mean(axis=1)                       # (b, F)
            logits = pool @ dense_w + dense_b           # (b, C)

            # softmax + cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = probs / len(yy)               # (b, C)

            # backward
            grad_dense_w = pool.T @ grad_logits + L2 * dense_w
            grad_dense_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ dense_w.T         # (b, F)

            grad_h = grad_pool[:, None, :] / d          # (b, 1, F) broadcast over d
            grad_h = grad_h * (conv_out > 0)            # ReLU grad

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                grad_conv_b[f] = grad_h[:, :, f].sum()
                for k in range(K):
                    grad_conv_w[f, k] = (zp[:, k:k+d] * grad_h[:, :, f]).sum()
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]

            # Adam update
            t = 1  # we'll use a global step counter
            # simpler: keep a global step
            # (omitted for brevity; use same Adam as label-linear)
            # We'll just use a step counter outside the loop.
            pass

    # Re-implement with a global step counter for Adam
    # (The above loop is incomplete; below is the full correct training loop)

    # Reset params and state
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    dense_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    dense_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, dense_w, dense_b]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            zp = Zpad[idx]
            yy = y[idx]
            bsz = len(idx)

            # forward
            conv_out = np.zeros((bsz, d, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += zp[:, k:k+d] * conv_w[f, k]
                conv_out[:, :, f] += conv_b[f]
            h = np.maximum(conv_out, 0)
            pool = h.mean(axis=1)
            logits = pool @ dense_w + dense_b

            # loss grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yy] -= 1.0
            grad_logits = probs / bsz

            # backward
            grad_dense_w = pool.T @ grad_logits + L2 * dense_w
            grad_dense_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ dense_w.T

            grad_h = grad_pool[:, None, :] / d
            grad_h *= (conv_out > 0)

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                grad_conv_b[f] = grad_h[:, :, f].sum()
                for k in range(K):
                    grad_conv_w[f, k] = (zp[:, k:k+d] * grad_h[:, :, f]).sum()
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # magic, version, d, C, F, K
    header = struct.pack("<6i", 0x434F4E56, 1, d, C, F, K)
    out = header
    out += norm_table.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += dense_w.astype("<f4").tobytes()
    out += dense_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * 1D conv (16 filters, kernel 5, pad 2) -> ReLU -> global avg pool -> dense(2) -> argmax.
 * Weight format: magic 0x434F4E56, version, d, C, F, K; float32 norm_table[d][256], conv_w[F][K], conv_b[F], dense_w[F][C], dense_b[C]. */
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
    if (nw < 24 || hd[0] != 0x434F4E56 || hd[1] != 1) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[2], C = hd[3], F = hd[4], K = hd[5];
    int pad = K / 2;
    if (C != 2 || d != 64 || F != 16 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }

    size_t expected = 24
        + (size_t)d * 256 * 4
        + (size_t)F * K * 4
        + (size_t)F * 4
        + (size_t)F * C * 4
        + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *norm_table = (const float *)(hd + 6);
    const float *conv_w = norm_table + (size_t)d * 256;
    const float *conv_b = conv_w + (size_t)F * K;
    const float *dense_w = conv_b + F;
    const float *dense_b = dense_w + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pool = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize input via lookup table
        float normalized[64];
        for (int j = 0; j < d; j++) normalized[j] = norm_table[j * 256 + xi[j]];

        // conv + ReLU + accumulate for global avg pool
        for (int f = 0; f < F; f++) pool[f] = 0.0f;

        for (int j = 0; j < d; j++) {
            for (int f = 0; f < F; f++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    if (idx >= 0 && idx < d) acc += normalized[idx] * conv_w[f * K + kk];
                }
                if (acc > 0.0f) pool[f] += acc;
            }
        }
        for (int f = 0; f < F; f++) pool[f] /= d;

        // dense
        for (int c = 0; c < C; c++) scores[c] = dense_b[c];
        for (int f = 0; f < F; f++) {
            float pf = pool[f];
            for (int c = 0; c < C; c++) scores[c] += pf * dense_w[f * C + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```