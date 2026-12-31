```hypothesis
Family: label-conv1d (small 1D CNN with 4 filters, kernel 3, global max pooling, linear head).
Why: Anomalies (spikes, level shifts, frequency changes) create local patterns in the 64-sample sinusoid; a tiny CNN can detect these translational-invariant features better than per-position linear weights, while adding only ~4*3+4*2=20 multiply-adds per item.
Failure: If dev accuracy <= label-linear or CPU cost per item exceeds 2x label-linear, the family does not justify its complexity.
```

```python
"""label-conv1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> conv1d(K=4, kernel=3, ReLU) -> global max pool -> linear(2).
Exported as: magic 0x434F4E56, d, K, C; float32 mean[d], std[d], conv_w[3*K], conv_b[K], fc_w[K*C], fc_b[C]."""
import json, math, struct, sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

K = 4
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)  # (n, d)

    # parameters
    conv_w = (rng.uniform(-1, 1, (3, K)) * math.sqrt(2.0 / 3)).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    fc_w = (rng.uniform(-1, 1, (K, C)) * math.sqrt(2.0 / K)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Z.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    Z_col = sliding_window_view(Z, window_shape=3, axis=1)  # (n, 62, 3)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            zc = Z_col[idx]          # (b, 62, 3)
            yy = y[idx]              # (b,)

            # forward
            conv_out = np.matmul(zc, conv_w) + conv_b          # (b, 62, K)
            relu_out = np.maximum(conv_out, 0)
            max_idx = np.argmax(relu_out, axis=1)              # (b, K)
            pool_out = relu_out[np.arange(len(idx))[:, None], max_idx, np.arange(K)]  # (b, K)
            logits = np.matmul(pool_out, fc_w) + fc_b          # (b, C)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            dlogits = (probs / len(yy)).astype(np.float32)     # (b, C)

            # backward fc
            dfc_w = np.matmul(pool_out.T, dlogits) + L2 * fc_w
            dfc_b = dlogits.sum(axis=0)
            dpool_out = np.matmul(dlogits, fc_w.T)             # (b, K)

            # backward max pool
            drelu_out = np.zeros_like(relu_out)
            drelu_out[np.arange(len(idx))[:, None], max_idx, np.arange(K)] = dpool_out

            # backward ReLU
            drelu_out *= (conv_out > 0).astype(np.float32)

            # backward conv
            dconv_w = np.einsum('bij,bik->jk', zc, drelu_out) + L2 * conv_w
            dconv_b = drelu_out.sum(axis=(0, 1))

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]

            # Adam update
            t = 1  # we'll use a global step counter
            # but we need a global step; simpler: use a single t for all batches
            # We'll keep a global step variable outside the loop
            # For simplicity, we'll use a single t that increments each batch
            # We'll restructure: move t outside.

    # The above loop is incomplete; we need a global step counter.
    # Let's rewrite the training loop with a global step.

    # Re-initialize params and state (we'll just redo the whole training with proper Adam)
    # Actually, we can keep the above but we need to track t.
    # Let's restart the training loop properly.

    # Re-initialize
    conv_w = (rng.uniform(-1, 1, (3, K)) * math.sqrt(2.0 / 3)).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    fc_w = (rng.uniform(-1, 1, (K, C)) * math.sqrt(2.0 / K)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            zc = Z_col[idx]
            yy = y[idx]

            conv_out = np.matmul(zc, conv_w) + conv_b
            relu_out = np.maximum(conv_out, 0)
            max_idx = np.argmax(relu_out, axis=1)
            pool_out = relu_out[np.arange(len(idx))[:, None], max_idx, np.arange(K)]
            logits = np.matmul(pool_out, fc_w) + fc_b

            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            dlogits = (probs / len(yy)).astype(np.float32)

            dfc_w = np.matmul(pool_out.T, dlogits) + L2 * fc_w
            dfc_b = dlogits.sum(axis=0)
            dpool_out = np.matmul(dlogits, fc_w.T)

            drelu_out = np.zeros_like(relu_out)
            drelu_out[np.arange(len(idx))[:, None], max_idx, np.arange(K)] = dpool_out
            drelu_out *= (conv_out > 0).astype(np.float32)

            dconv_w = np.einsum('bij,bik->jk', zc, drelu_out) + L2 * conv_w
            dconv_b = drelu_out.sum(axis=(0, 1))

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<4i", magic, d, K, C)
    out = header
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: one byte class per record (4-byte LE length + byte). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || K != 4 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16 + (long)d * 4 * 2 + (long)3 * K * 4 + (long)K * 4 + (long)K * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + 3 * K;
    const float *fc_w = conv_b + K;
    const float *fc_b = fc_w + K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *norm = malloc(d * sizeof(float));
    float *conv_out = malloc(62 * K * sizeof(float));
    float pool[K];
    float logits[C];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];

        // conv1d + ReLU
        for (int f = 0; f < K; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < 62; t++) {
                float sum = conv_b[f];
                for (int jj = 0; jj < 3; jj++) sum += norm[t + jj] * conv_w[f * 3 + jj];
                float v = sum > 0.0f ? sum : 0.0f;
                if (v > maxv) maxv = v;
            }
            pool[f] = maxv;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < K; f++) sum += pool[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(wb); free(x); free(norm); free(conv_out);
    return 0;
}
```