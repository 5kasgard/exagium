```hypothesis
Family: label-cnn1d – a tiny 1D CNN (16 filters, kernel 5, global max-pool, linear head).
Why: Anomalies are local (spike) or spectral (frequency shift); convolutions capture such patterns better than a linear model while staying extremely small (~130 params).
Failure: If dev accuracy does not beat label-linear by ≥0.5% absolute, the extra complexity is not justified.
```
```python
"""label-cnn1d: 1D CNN for fixed-size byte-label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-byte z-score -> Conv1D(16 filters, kernel=5, valid) -> ReLU -> GlobalMaxPool -> Linear(2).
Exported weights: magic 0x434E4E31, d, F, K, C; float32 mean[d], std[d], W_conv[F][K], b_conv[F], W_lin[F][C], b_lin[C]."""
import json, math, struct, sys
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100
FILTERS, KERNEL = 16, 5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # Per-byte z-scoring
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = ((X - mean) / std).astype(np.float32)  # (n, d)

    # Parameters
    W_conv = (rng.uniform(-1, 1, (FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    b_conv = np.zeros(FILTERS, np.float32)
    W_lin = (rng.uniform(-1, 1, (FILTERS, C)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_norm.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_norm[idx]          # (b, d)
            yy = y[idx]              # (b,)

            # Forward
            windows = sliding_window_view(x, KERNEL, axis=1)   # (b, d-K+1, K)
            conv = np.einsum('bij,fj->bif', windows, W_conv) + b_conv  # (b, L, F)  L = d-K+1
            relu = np.maximum(conv, 0)
            pool = relu.max(axis=1)                         # (b, F)
            logits = pool @ W_lin + b_lin                   # (b, C)

            # Loss gradient (softmax cross-entropy)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            dlogits = probs / len(yy)                       # (b, C)

            # Backprop
            dW_lin = pool.T @ dlogits + L2 * W_lin
            db_lin = dlogits.sum(axis=0)
            dpool = dlogits @ W_lin.T                       # (b, F)
            drelu = dpool[:, None, :] * (conv > 0)          # (b, L, F)
            dW_conv = np.einsum('bij,bif->fj', windows, drelu) / len(yy) + L2 * W_conv
            db_conv = drelu.sum(axis=(0,1)) / len(yy)

            grads = [dW_conv, db_conv, dW_lin, db_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, FILTERS, KERNEL, C)
    body = (mean.tobytes() + std.tobytes() +
            W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes() +
            W_lin.astype("<f4").tobytes() + b_lin.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output record: 1 byte class index. */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t*)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d <= 0 || F <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    int L = d - K + 1;
    long expected = 20L + 4L*(d + d + (long)F*K + F + (long)F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *mean = (const float*)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * L * F);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize and im2col on the fly
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < L; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    float xn = (xi[t+kk] - mean[t+kk]) / std[t+kk];
                    sum += xn * W_conv[(long)f * K + kk];
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0;
                if (conv_out[t * F + f] > maxv) maxv = conv_out[t * F + f];
            }
            pool[f] = maxv;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pool[f] * W_lin[(long)f * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```