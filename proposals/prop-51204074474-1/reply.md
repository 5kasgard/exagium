```hypothesis
Family: label-conv1d (1D convolutional net with global average pooling). Why: anomalies (spikes, level shifts, frequency changes) create distinctive local temporal patterns in the 64-sample windows; a small shared-weight convolution captures these translation-invariantly, while per-position normalization handles the sinusoidal non-stationarity. Global pooling yields a fixed-size representation for a tiny dense head. This should beat the per-position linear model (label-linear) on accuracy with only ~2k FLOPs/item. Failure: if dev accuracy does not exceed label-linear by ≥1% the inductive bias is wrong for this signal.
```
```python
"""label-conv1d: 1D conv (1->H, kernel=5, padding=2) + ReLU + global avg pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Exports: magic 0x434F4E56, d, H, C, K;
float32 mean[d], std[d], conv_w[H][K], conv_b[H], dense_w[H][C], dense_b[C]."""
import json, math, struct, sys

import numpy as np

H, K = 8, 5          # 8 filters, kernel size 5
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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

    # per-position normalization
    mu = X_bytes.mean(axis=0).astype(np.float32)
    sd = X_bytes.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X = ((X_bytes.astype(np.float32) - mu) / sd)  # (n, d)

    # init weights
    conv_w = (rng.uniform(-1, 1, (H, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    dense_w = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    dense_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, dense_w, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    # padding indices for same convolution
    pad = K // 2
    idx_base = np.arange(K) - pad  # [-2,-1,0,1,2]

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]           # (b, d)
            yy = y[idx]          # (b,)

            # forward
            # conv: (b, d, H)
            conv_out = np.zeros((len(idx), d, H), np.float32)
            for h in range(H):
                w = conv_w[h]
                b = conv_b[h]
                for k_off, w_k in enumerate(w):
                    pos = idx_base[k_off]
                    if pos < 0:
                        src = x[:, :d + pos]
                        dst = conv_out[:, -pos:, h]
                    elif pos > 0:
                        src = x[:, pos:]
                        dst = conv_out[:, :-pos, h]
                    else:
                        src = x
                        dst = conv_out[:, :, h]
                    dst += src * w_k
                conv_out[:, :, h] += b
            # ReLU
            np.maximum(conv_out, 0, out=conv_out)
            # global average pool -> (b, H)
            pooled = conv_out.mean(axis=1)
            # dense
            logits = pooled @ dense_w + dense_b  # (b, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)  # (b, C)

            # backward dense
            grad_dense_w = pooled.T @ grad_logits + L2 * dense_w
            grad_dense_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ dense_w.T  # (b, H)

            # backward ReLU
            grad_conv = grad_pooled[:, None, :] * (conv_out > 0)  # (b, d, H)

            # backward conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for h in range(H):
                grad_conv_b[h] = grad_conv[:, :, h].sum()
                for k_off, w_k in enumerate(conv_w[h]):
                    pos = idx_base[k_off]
                    if pos < 0:
                        src = x[:, :d + pos]
                        g = grad_conv[:, -pos:, h]
                    elif pos > 0:
                        src = x[:, pos:]
                        g = grad_conv[:, :-pos, h]
                    else:
                        src = x
                        g = grad_conv[:, :, h]
                    grad_conv_w[h, k_off] = (src * g).sum() + L2 * w_k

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
    # magic, d, H, C, K
    out = struct.pack("<5i", 0x434F4E56, d, H, C, K)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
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
 * 1D conv (1->H, kernel=5, padding=2) + ReLU + global avg pool + linear -> argmax.
 * Weights: magic 0x434F4E56, d, H, C, K; float32 mean[d], std[d], conv_w[H][K], conv_b[H], dense_w[H][C], dense_b[C]. */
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
    uint8_t *wbytes = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbytes;
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], K = hd[4];
    if (d != 64 || C != 2 || K != 5 || H <= 0 || H > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 + (size_t)(d + d + H*K + H + H*C + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *conv_w = ptr; ptr += (size_t)H * K;
    const float *conv_b = ptr; ptr += H;
    const float *dense_w = ptr; ptr += (size_t)H * C;
    const float *dense_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = (float *)malloc(d * sizeof(float));
    float *conv_out = (float *)malloc((size_t)d * H * sizeof(float));
    float *pooled = (float *)malloc(H * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv1d with padding=2 (zero padding)
        int pad = K / 2;
        for (int h = 0; h < H; h++) {
            const float *w = conv_w + (size_t)h * K;
            float b = conv_b[h];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - pad + kk;
                    if (idx >= 0 && idx < d) sum += xnorm[idx] * w[kk];
                }
                conv_out[(size_t)t * H + h] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // global average pooling
        for (int h = 0; h < H; h++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[(size_t)t * H + h];
            pooled[h] = sum / d;
        }

        // dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int h = 0; h < H; h++) sum += pooled[h] * dense_w[(size_t)h * C + c];
            logits[c] = sum;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(xnorm); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```