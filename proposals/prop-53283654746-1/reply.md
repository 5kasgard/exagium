```hypothesis
Family: label-tcn1 (Temporal ConvNet, 1 layer). Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a 1D convolution with kernel 5 can detect better than per-position linear weights. Global average pooling gives translation invariance. The model adds only ~66 learnable params (conv + linear) on top of the same per-position z-scored features, so CPU cost stays low (~2.5k MACs/item). Failure mode: If dev accuracy does not exceed label-linear, the anomalies may not have consistent local signatures or the linear model's position-specific weights already capture them.
```
```python
"""label-tcn1: 1D temporal conv (8 filters, kernel 5) + ReLU + global avg pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. Exports weights as:
magic 0x54434E31, d, H, C, K; float32 zscore[d][256], conv_w[H][K], conv_b[H], lin_w[H][C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

H = 8          # number of conv filters
K = 5          # kernel size
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100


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
    C = card["classes"]
    d = X_bytes.shape[1]
    assert d == 64 and C == 2 and all(t == "ordinal" for t in card["input"]["types"])

    rng = np.random.default_rng(SEED)

    # per-position z-score tables
    zscore = np.zeros((d, 256), dtype=np.float32)
    for j in range(d):
        v = X_bytes[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        zscore[j] = ((np.arange(256) - mu) / sd).astype(np.float32)

    # normalized float features
    X = zscore[np.arange(d), X_bytes.T].T  # (N, d)

    # model parameters
    conv_w = (rng.uniform(-1, 1, (H, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(H, dtype=np.float32)
    lin_w = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    lin_b = np.zeros(C, dtype=np.float32)
    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    P = d - K + 1  # 60 positions after conv
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]           # (B, d)
            yy = y[idx]          # (B,)

            # forward
            # im2col: (B, P, K)
            x_col = np.lib.stride_tricks.sliding_window_view(x, K, axis=1)
            conv_out = x_col @ conv_w.T + conv_b  # (B, P, H)
            relu_out = np.maximum(conv_out, 0)
            pool = relu_out.mean(axis=1)          # (B, H)
            logits = pool @ lin_w + lin_b         # (B, C)

            # softmax + cross-entropy gradient
            max_logit = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logit)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            dlogits = (probs / len(yy)).astype(np.float32)  # (B, C)

            # backward
            dlin_w = pool.T @ dlogits                         # (H, C)
            dlin_b = dlogits.sum(axis=0)                      # (C,)
            dpool = dlogits @ lin_w.T                         # (B, H)
            drelu = dpool[:, None, :] * (conv_out > 0)        # (B, P, H)
            dconv_w = np.einsum('bpk,bph->kh', x_col, drelu)  # (K, H)
            dconv_b = drelu.sum(axis=(0, 1))                  # (H,)
            dx_col = drelu @ conv_w                           # (B, P, K)

            # fold dx_col back to dx (B, d)
            dx = np.zeros_like(x)
            for k in range(K):
                dx[:, k:k+P] += dx_col[:, :, k]

            grads = [dconv_w.T.astype(np.float32), dconv_b.astype(np.float32),
                     dlin_w.astype(np.float32), dlin_b.astype(np.float32)]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8) + LR * L2 * p

    # export
    magic = 0x54434E31  # 'TCN1'
    header = struct.pack("<5i", magic, d, H, C, K)
    out = header
    out += zscore.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-tcn1 inference: ./infer weights.bin in.rec N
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], K = hd[4];
    int P = d - K + 1;
    if (d != 64 || H != 8 || C != 2 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 + (long)H * K + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *zscore = (const float *)(hd + 5);
    const float *conv_w = zscore + (long)d * 256;
    const float *conv_b = conv_w + (long)H * K;
    const float *lin_w = conv_b + H;
    const float *lin_b = lin_w + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xf[64];
    float conv_out[8][60];
    float pool[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score lookup
        for (int j = 0; j < d; j++) xf[j] = zscore[(long)j * 256 + xi[j]];

        // conv + ReLU
        for (int c = 0; c < H; c++) {
            for (int p = 0; p < P; p++) {
                float acc = conv_b[c];
                for (int kk = 0; kk < K; kk++) acc += xf[p + kk] * conv_w[(long)c * K + kk];
                conv_out[c][p] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // global average pool
        for (int c = 0; c < H; c++) {
            float sum = 0.0f;
            for (int p = 0; p < P; p++) sum += conv_out[c][p];
            pool[c] = sum / P;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = lin_b[c];
            for (int h = 0; h < H; h++) acc += pool[h] * lin_w[(long)h * C + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```