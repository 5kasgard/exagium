```hypothesis
Family: label-cnn1d – a tiny 1D CNN (16 filters, kernel 5, valid conv + global average pooling + linear).
Why: Anomalies are local (spikes) or global (level/frequency shifts). A small CNN captures local patterns with weight sharing and summarizes globally, giving better accuracy than linear models at minimal extra cost.
Failure: If dev accuracy does not exceed label-linear, or inference latency grows beyond ~2× label-linear.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1D(16 filters, kernel=5, valid) -> ReLU -> GlobalAvgPool -> Linear(2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic 0x434E4E31, d, C, F, K; float32 mean[d], std[d], W_conv[F,K], b_conv[F], W_fc[F,C], b_fc[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F, K = 16, 5          # filters, kernel size
MAGIC = 0x434E4E31    # 'CNN1' little-endian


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
    assert d == 64 and C == 2 and F == 16 and K == 5

    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)          # (n, d)

    # parameters
    W_conv = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_fc   = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_fc   = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    valid_len = d - K + 1
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]                    # (b, d)
            yy = y[idx]

            # unfold for valid convolution
            x_unfold = np.lib.stride_tricks.sliding_window_view(x, K, axis=1)   # (b, valid_len, K)

            # forward
            conv = np.einsum('btk,fk->btf', x_unfold, W_conv) + b_conv         # (b, valid_len, F)
            relu = np.maximum(conv, 0)
            pool = relu.mean(axis=1)                                           # (b, F)
            logits = pool @ W_fc.T + b_fc                                      # (b, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            dlogits = (probs / len(yy)).astype(np.float32)

            # backward
            dW_fc = dlogits.T @ pool + L2 * W_fc
            db_fc = dlogits.sum(axis=0)
            dpool = dlogits @ W_fc                                               # (b, F)

            drelu = dpool[:, None, :] / valid_len                                # (b, valid_len, F)
            drelu *= (conv > 0)

            dW_conv = np.einsum('btf,btk->fk', drelu, x_unfold) + L2 * W_conv
            db_conv = drelu.sum(axis=(0, 1))

            dx_unfold = np.einsum('btf,fk->btk', drelu, W_conv)                  # (b, valid_len, K)
            dx = np.zeros_like(x)
            for t in range(valid_len):
                dx[:, t:t+K] += dx_unfold[:, t, :]

            grads = [dW_conv, db_conv, dW_fc, db_fc]

            # Adam update
            t = 0
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                t += 1
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export weights
    out = struct.pack("<5i", MAGIC, d, C, F, K)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic 0x434E4E31, int32 d,C,F,K; float32 mean[d], std[d], W_conv[F*K], b_conv[F], W_fc[F*C], b_fc[C]. */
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
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 16 || K != 5) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    int valid_len = d - K + 1;                    // 60
    size_t expected = 20 + 4L * (2L*d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + F * K;
    const float *W_fc   = b_conv + F;
    const float *b_fc   = W_fc   + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(valid_len * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // valid convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = W_conv + f * K;
            float bias = b_conv[f];
            for (int t = 0; t < valid_len; t++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) sum += xn[t + kk] * w[kk];
                conv_out[t * F + f] = sum > 0 ? sum : 0;
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < valid_len; t++) sum += conv_out[t * F + f];
            pool[f] = sum / valid_len;
        }

        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pool[f] * W_fc[f * C + c];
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