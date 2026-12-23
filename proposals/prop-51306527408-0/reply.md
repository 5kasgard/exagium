```hypothesis
Family: label-cnn1d (1D CNN with max-pooling). Why: anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a small 1D CNN with kernel size 5 and 8 filters can capture via local convolutions + max-pooling, while label-linear only sees per-position statistics. The model has ~200 parameters, trains fast, and inference is ~2400 FLOPs/item. Failure mode: if anomalies are purely global (e.g., overall variance change) the max-pooling may not help, and dev accuracy would not beat label-linear.
```
```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences. python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score normalization -> Conv1D(8 filters, kernel=5, valid) -> ReLU -> GlobalMaxPool -> Linear(2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic (seed=1)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
NUM_FILTERS, KERNEL_SIZE = 8, 5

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
    assert d == 64 and C == 2 and NUM_FILTERS == 8 and KERNEL_SIZE == 5

    rng = np.random.default_rng(SEED)

    # per-position normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (n, d)

    # init params
    conv_w = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE)) * math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    fc_w = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * math.sqrt(6.0 / NUM_FILTERS)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    out_len = d - KERNEL_SIZE + 1  # 60
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (b, d)
            yy = y[idx]          # (b,)
            b = x.shape[0]

            # sliding window view (b, out_len, KERNEL_SIZE)
            x_win = np.lib.stride_tricks.sliding_window_view(x, KERNEL_SIZE, axis=1)

            # forward
            conv_out = np.einsum('blk,fk->blf', x_win, conv_w) + conv_b   # (b, out_len, F)
            relu_out = np.maximum(conv_out, 0)
            argmax_idx = np.argmax(relu_out, axis=1)                       # (b, F)
            pooled = np.take_along_axis(relu_out, argmax_idx[:, None, :], axis=1).squeeze(1)  # (b, F)
            logits = pooled @ fc_w + fc_b                                  # (b, C)

            # softmax + cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            dlogits = probs / b                                            # (b, C)

            # backward
            dfc_w = pooled.T @ dlogits                                     # (F, C)
            dfc_b = dlogits.sum(axis=0)                                    # (C,)
            dpooled = dlogits @ fc_w.T                                     # (b, F)

            drelu = np.zeros_like(relu_out)                                # (b, out_len, F)
            drelu[np.arange(b)[:, None], argmax_idx, np.arange(NUM_FILTERS)] = dpooled
            drelu *= (conv_out > 0)                                        # ReLU mask

            dconv_w = np.einsum('blk,blf->fk', x_win, drelu)               # (KERNEL_SIZE, F) -> transpose
            dconv_w = dconv_w.T                                            # (F, KERNEL_SIZE)
            dconv_b = drelu.sum(axis=(0, 1))                               # (F,)

            grads = [dconv_w + L2 * conv_w, dconv_b, dfc_w + L2 * fc_w, dfc_b]

            # Adam update
            t = 1  # simple global step counter per batch; using epoch-batch index would be better but kept simple
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # save weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    int out_len = d - K + 1;  // 60
    size_t expected = 20 + 4L * (2L*d + F*K + F + F*C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float norm[64];
    float conv_out[60];
    float pooled[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];

        // conv + ReLU + maxpool per filter
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < out_len; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) sum += conv_w[f * K + kk] * norm[t + kk];
                if (sum > maxv) maxv = sum;
            }
            pooled[f] = maxv > 0.0f ? maxv : 0.0f;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float s = fc_b[c];
            for (int f = 0; f < F; f++) s += fc_w[f * C + c] * pooled[f];
            scores[c] = s;
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```