```hypothesis
Family: label-cnn1d – a 1D convolutional network (8 filters, kernel 5, ReLU, global max‑pool, linear).
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns; convolutions detect them better than linear models while staying tiny (≈150 params).
Failure: Dev accuracy not above label‑linear or inference cost per item exceeds 2× label‑linear.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position z-score -> Conv1D(8 filters, kernel=5, padding='same') -> ReLU
-> GlobalMaxPool -> Linear(2) -> Softmax. Adam lr=3e-3, L2=1e-4, batch=64, epochs=100.
Exports: magic, d, F, K, C, mean[d], std[d], conv_w[F,K], conv_b[F], fc_w[F,C], fc_b[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F, K, C = 8, 5, 2          # filters, kernel size, classes
PAD = K // 2               # same padding

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # per-position z-score on training set
    mean = X.mean(axis=0).astype(np.float32)
    std  = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xn = ((X - mean) / std).astype(np.float32)   # (n, d)

    # He initialization
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w   = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    fc_b   = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]                 # (b, d)
            yy = y[idx]
            b = x.shape[0]

            # pad for same convolution
            x_pad = np.pad(x, ((0,0),(PAD,PAD)), mode='constant')   # (b, d+2*pad)
            # sliding window view: (b, d, K)
            strides = x_pad.strides
            x_win = np.lib.stride_tricks.as_strided(x_pad, shape=(b, d, K), strides=(strides[0], strides[1], strides[1]))

            # forward conv
            conv_out = np.einsum('bdk,fk->bdf', x_win, conv_w) + conv_b   # (b, d, F)
            relu_out = np.maximum(conv_out, 0)
            # global max pool + record argmax indices
            pool_out = np.max(relu_out, axis=1)                           # (b, F)
            max_idx  = np.argmax(relu_out, axis=1)                        # (b, F)

            # linear
            logits = pool_out @ fc_w + fc_b                               # (b, C)
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            dlogits = probs / b                                           # (b, C)

            # gradients
            dfc_w = pool_out.T @ dlogits + L2 * fc_w
            dfc_b = dlogits.sum(axis=0)
            dpool = dlogits @ fc_w.T                                      # (b, F)

            # backprop through max pool
            drelu = np.zeros_like(relu_out)
            drelu[np.arange(b)[:,None], max_idx, np.arange(F)] = dpool
            # backprop through ReLU
            dconv = drelu * (conv_out > 0)

            # conv gradients
            dconv_w = np.einsum('bdk,bdf->fk', x_win, dconv) + L2 * conv_w
            dconv_b = dconv.sum(axis=(0,1))

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export weights
    magic = 0x434E4E31  # "CNN1"
    out = struct.pack("<5i", magic, d, F, K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int PAD = K / 2;
    size_t expected = 20 + (size_t)d * 4 * 2 + (size_t)F * K * 4 + (size_t)F * 4 + (size_t)F * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    float *mean = (float *)(hd + 5);
    float *std  = mean + d;
    float *conv_w = (float *)(std + d);
    float *conv_b = conv_w + (size_t)F * K;
    float *fc_w   = conv_b + F;
    float *fc_b   = fc_w + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float x_pad[64 + 4];   // d + 2*PAD = 64+4=68, but we only need 64+K-1 = 68
    float conv_out[64];
    float pooled[8];
    float logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize and pad
        for (int j = 0; j < d; j++) {
            x_pad[PAD + j] = (xi[j] - mean[j]) / std[j];
        }
        for (int j = 0; j < PAD; j++) x_pad[j] = 0.0f;
        for (int j = 0; j < PAD; j++) x_pad[d + PAD + j] = 0.0f;

        // convolution + ReLU + global max pool per filter
        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += x_pad[t + kk] * conv_w[f * K + kk];
                }
                if (sum < 0) sum = 0.0f;          // ReLU
                if (sum > max_val) max_val = sum;
            }
            pooled[f] = max_val;
        }

        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * fc_w[f * C + c];
            }
            logits[c] = sum;
        }

        // argmax (first max wins)
        out_byte = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```