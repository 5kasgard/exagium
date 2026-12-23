```hypothesis
Family: label-cnn1d (1D convolutional net on per-byte embeddings). Anomalies (spikes, level shifts, frequency changes) are local or global temporal patterns that a linear per-byte model cannot capture. A small CNN with kernel size 3, 8 filters, and global average pooling learns shift-invariant detectors for such patterns. If dev accuracy does not exceed label-linear by >1%, the model is too weak for this signal.
```

```python
"""label-cnn1d: 1D CNN on per-byte embeddings for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: Embedding(256->E), Conv1d(E->F, k=3, pad=1), ReLU, GlobalAvgPool, Linear(F->C).
Hyperparameters: E=4, F=8, lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Deterministic (seed 1), single thread, numpy only.
Weights format (little-endian):
  int32 magic=0x434E4E31, d, E, F, K, C
  float32 emb[256*E], conv_w[F*E*K], conv_b[F], fc_w[C*F], fc_b[C]"""
import json, math, struct, sys

import numpy as np

E = 4          # embedding dimension
F = 8          # number of filters
K = 3          # kernel size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, k):  # x: (n, d, E) -> (n, d, E*k) with padding=1
    n, d, e = x.shape
    pad = k // 2
    xp = np.pad(x, ((0,0),(pad,pad),(0,0)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(xp, (k, e), axis=(1,2))
    # cols shape (n, d, k, e) -> (n, d, k*e)
    return cols.reshape(n, d, k*e)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]  # 64
    C = card["classes"]         # 2

    rng = np.random.default_rng(SEED)
    # Embedding
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    # Conv weights: (F, E, K) -> (F, E*K)
    conv_w = (rng.uniform(-1, 1, (F, E*K)) * math.sqrt(6.0 / (E*K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # FC weights: (F, C)
    fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_bytes.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_bytes[idx]  # (b, d)
            yy = y[idx]
            b = xb.shape[0]

            # Forward
            x_emb = emb[xb]  # (b, d, E)
            x_col = im2col(x_emb, K)  # (b, d, E*K)
            conv_out = x_col @ conv_w.T + conv_b  # (b, d, F)
            h = np.maximum(conv_out, 0)  # ReLU
            pool = h.mean(axis=1)  # (b, F)
            logits = pool @ fc_w + fc_b  # (b, C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = (probs / b).astype(np.float32)  # (b, C)

            # Backprop
            grad_fc_w = pool.T @ grad_logits + L2 * fc_w  # (F, C)
            grad_fc_b = grad_logits.sum(axis=0)            # (C)
            grad_pool = grad_logits @ fc_w.T               # (b, F)
            grad_h = grad_pool[:, None, :] / d             # (b, 1, F) -> broadcast to (b, d, F)
            grad_h = grad_h * (conv_out > 0)               # ReLU grad
            grad_conv_w = np.einsum('bij,bik->jk', grad_h, x_col) + L2 * conv_w  # (F, E*K)
            grad_conv_b = grad_h.sum(axis=(0,1))           # (F)
            grad_x_col = grad_h @ conv_w                   # (b, d, E*K)
            # gradient wrt x_emb: need to scatter grad_x_col back to (b, d, E)
            grad_x_emb = np.zeros_like(x_emb)
            pad = K // 2
            for i in range(K):
                grad_x_emb[:, pad:pad+d, i*E:(i+1)*E] += grad_x_col[:, :, i*E:(i+1)*E]
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, xb.ravel(), grad_x_emb.reshape(-1, E))
            grad_emb += L2 * emb

            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    emb, conv_w, conv_b, fc_w, fc_b = params
    magic = 0x434E4E31  # "CNN1"
    hdr = struct.pack("<6i", magic, d, E, F, K, C)
    out = hdr
    out += emb.astype("<f4").tobytes()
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
 * Input record: d bytes (d=64). Output: 1 byte class index (0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d, E, F, K, C
 *   float32 emb[256*E], conv_w[F*E*K], conv_b[F], fc_w[C*F], fc_b[C] */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (C != 2 || d != 64 || E != 4 || F != 8 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 24 + 4L*(256*E + F*E*K + F + C*F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float*)(hd + 6);
    const float *conv_w = emb + 256*E;
    const float *conv_b = conv_w + F*E*K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + C*F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(d * E * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < d; t++) {
            const float *e = emb + xi[t] * E;
            for (int j = 0; j < E; j++) x_emb[t*E + j] = e[j];
        }

        // Conv1D with padding=1 (K=3)
        int pad = K/2;
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int ki = 0; ki < K; ki++) {
                    int ti = t - pad + ki;
                    if (ti >= 0 && ti < d) {
                        const float *w = conv_w + f*(E*K) + ki*E;
                        const float *xe = x_emb + ti*E;
                        for (int j = 0; j < E; j++) sum += xe[j] * w[j];
                    }
                }
                conv_out[t*F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[t*F + f];
            pool[f] = sum / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * fc_w[c*F + f];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```