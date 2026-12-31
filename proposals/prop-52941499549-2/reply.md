```hypothesis
Family: label-cnn1d. A tiny 1D CNN (16 filters, kernel 3, global max pooling, linear) captures local temporal patterns (spikes, level shifts, frequency changes) that per-position linear models miss. With ~100 parameters it trains in seconds and runs in a few microseconds per item. If it fails to beat label-linear, the anomalies may be too global or the quantization too coarse for a 3-sample receptive field.
```

```python
"""label-cnn1d: 1D CNN with global max pooling for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy+stdlib only.
Architecture: input 64 bytes -> normalize -> Conv1D(16 filters, kernel 3, padding same)
-> ReLU -> GlobalMaxPool -> Linear(2) -> softmax.
Exported weights: magic 0x434E4E31, d, C, F, K; float32 W_conv[F,K], b_conv[F], W_lin[F,C], b_lin[C]."""
import json, math, struct, sys

import numpy as np

F = 16          # number of filters
K = 3           # kernel size (odd)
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
    d = card["input"]["bytes"]
    C = card["classes"]
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Normalize to [-1, 1]
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5

    rng = np.random.default_rng(SEED)
    # He initialization for ReLU
    W_conv = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    b_conv = np.zeros(F, dtype=np.float32)
    W_lin = rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    half = K // 2
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (B, d)
            yy = y[idx]
            B = x.shape[0]

            # ----- forward -----
            # Conv1D with padding same
            conv = np.zeros((B, d, F), dtype=np.float32)
            for f in range(F):
                w = W_conv[f]
                conv[:, :, f] = b_conv[f]
                for k in range(K):
                    pos = k - half
                    if pos < 0:
                        conv[-pos:, :, f] += x[:d + pos, None] * w[k]
                    elif pos > 0:
                        conv[:-pos, :, f] += x[pos:, None] * w[k]
                    else:
                        conv[:, :, f] += x * w[k]

            relu = np.maximum(conv, 0)
            # Global max pooling
            pool = np.max(relu, axis=1)                 # (B, F)
            argmax = np.argmax(relu, axis=1)            # (B, F) for backward
            logits = pool @ W_lin + b_lin               # (B, C)

            # Softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(B), yy] + 1e-12).mean()

            # ----- backward -----
            dlogits = probs.copy()
            dlogits[np.arange(B), yy] -= 1.0
            dlogits /= B

            # Linear
            dW_lin = pool.T @ dlogits + L2 * W_lin
            db_lin = dlogits.sum(axis=0)
            dpool = dlogits @ W_lin.T                   # (B, F)

            # Max pooling
            drelu = np.zeros_like(relu)
            for b in range(B):
                for f in range(F):
                    drelu[b, argmax[b, f], f] = dpool[b, f]

            # ReLU
            dconv = drelu * (conv > 0)

            # Conv
            dW_conv = np.zeros_like(W_conv)
            db_conv = np.zeros_like(b_conv)
            for f in range(F):
                db_conv[f] = dconv[:, :, f].sum()
                for k in range(K):
                    pos = k - half
                    grad = 0.0
                    if pos < 0:
                        grad = np.sum(x[:d + pos, None] * dconv[-pos:, :, f])
                    elif pos > 0:
                        grad = np.sum(x[pos:, None] * dconv[:-pos, :, f])
                    else:
                        grad = np.sum(x * dconv[:, :, f])
                    dW_conv[f, k] = grad + L2 * W_conv[f, k]

            grads = [dW_conv, db_conv, dW_lin, db_lin]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x434E4E31  # "CNN1"
    out = struct.pack("<5i", magic, d, C, F, K)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (d != 64 || C != 2 || F != 16 || K != 3) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    long expected = 20L + 4L * ((long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + (long)F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float conv_out[64][16];
    float pool_out[16];
    float logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input to [-1, 1]
        float in[64];
        for (int j = 0; j < d; j++) in[j] = (xi[j] - 127.5f) / 127.5f;

        // Conv1D with padding same (K=3, half=1)
        for (int f = 0; f < F; f++) {
            const float *w = W_conv + f * K;
            float bias = b_conv[f];
            for (int j = 0; j < d; j++) {
                float sum = bias;
                // k=0 -> pos = j-1
                if (j > 0) sum += in[j - 1] * w[0];
                // k=1 -> pos = j
                sum += in[j] * w[1];
                // k=2 -> pos = j+1
                if (j + 1 < d) sum += in[j + 1] * w[2];
                conv_out[j][f] = sum;
            }
        }

        // ReLU + Global Max Pool
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int j = 0; j < d; j++) {
                float v = conv_out[j][f];
                if (v < 0) v = 0;
                conv_out[j][f] = v;
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv;
        }

        // Linear
        for (int c = 0; c < C; c++) logits[c] = b_lin[c];
        for (int f = 0; f < F; f++) {
            float pf = pool_out[f];
            for (int c = 0; c < C; c++) logits[c] += pf * W_lin[f * C + c];
        }

        // Argmax
        int best = 0;
        if (logits[1] > logits[0]) best = 1;
        out_byte = (unsigned char)best;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```