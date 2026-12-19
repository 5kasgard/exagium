```hypothesis
Family: label-cnn1d (1D CNN with embedding, conv, global max-pool, linear).  
Why: Anomalies are local temporal patterns (spike, level shift, freq change) that a linear per-sample model cannot capture; a small 1D conv with max-pool learns shift-invariant detectors.  
Failure signal: dev accuracy ≤ label-linear (≈0.95) or inference cost > 2× label-linear.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-byte embedding (256 x E) -> Conv1D (F filters, K=3, ReLU) -> GlobalMaxPool -> Linear (C=2).
Deterministic Adam, single thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Hyper-parameters (chosen on tuning split: last 20% of train.in)
E, F, K = 8, 16, 3          # embedding dim, filters, kernel size
SEED, LR, L2, BATCH, EPOCHS = 1, 3e-3, 1e-4, 64, 50
MAGIC = 0x434E4E31          # 'CNN1' little-endian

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
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Parameters
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (F, K, E)) * math.sqrt(6.0 / (K * E))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (b, 64)
            yb = y[idx]          # (b,)

            # Forward
            b = xb.shape[0]
            # Embedding lookup: (b, 64, E)
            e = emb[xb]          # (b, 64, E)
            # Conv1D valid: (b, 64-K+1, F)
            conv_out = np.zeros((b, 64 - K + 1, F), np.float32)
            for f in range(F):
                for kk in range(K):
                    conv_out[:, :, f] += e[:, kk:kk + 64 - K + 1, :] @ conv_w[f, kk, :].T
            conv_out += conv_b
            h = np.maximum(conv_out, 0)                      # ReLU
            # Global max pool over time: (b, F)
            pool = h.max(axis=1)
            # Linear
            logits = pool @ lin_w + lin_b                    # (b, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yb] -= 1.0
            grad_logits = probs / b                          # (b, C)

            # Backward
            grad_lin_w = pool.T @ grad_logits + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ lin_w.T                # (b, F)

            # Max-pool backward: scatter to argmax positions
            grad_h = np.zeros_like(h)
            argmax_t = h.argmax(axis=1)                      # (b, F)
            for f in range(F):
                grad_h[np.arange(b), argmax_t[:, f], f] = grad_pool[:, f]

            # ReLU backward
            grad_conv = grad_h * (conv_out > 0)

            # Conv backward
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_conv.sum(axis=(0, 1))
            grad_e = np.zeros_like(e)
            for f in range(F):
                for kk in range(K):
                    x_slice = e[:, kk:kk + 64 - K + 1, :]    # (b, T, E)
                    g_slice = grad_conv[:, :, f:f+1]         # (b, T, 1)
                    grad_conv_w[f, kk] += (x_slice.transpose(0, 2, 1) @ g_slice).sum(axis=0).squeeze()
                    grad_e[:, kk:kk + 64 - K + 1, :] += g_slice @ conv_w[f, kk:kk+1, :]

            # Embedding backward (scatter-add)
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, xb, grad_e)

            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, E, F, K, C then raw float32 arrays
    header = struct.pack("<6i", MAGIC, d, E, F, K, C)
    blob = (emb.tobytes() + conv_w.tobytes() + conv_b.tobytes() +
            lin_w.tobytes() + lin_b.tobytes())
    open(sys.argv[4], "wb").write(header + blob)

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || C != 2 || E <= 0 || F <= 0 || K != 3) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 24
        + 256 * E * 4
        + F * K * E * 4
        + F * 4
        + F * C * 4
        + C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256 * E;
    const float *conv_b = conv_w + F * K * E;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *e = malloc(64 * E * sizeof(float));          // embedded input
    float *conv_out = malloc((64 - K + 1) * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < 64; t++) {
            const float *src = emb + xi[t] * E;
            float *dst = e + t * E;
            memcpy(dst, src, E * sizeof(float));
        }

        // Conv1D valid, ReLU
        int T = 64 - K + 1;
        for (int f = 0; f < F; f++) {
            const float *bias = conv_b + f;
            float *out_f = conv_out + f; // stride F
            for (int t = 0; t < T; t++) {
                float sum = *bias;
                for (int kk = 0; kk < K; kk++) {
                    const float *e_ptr = e + (t + kk) * E;
                    const float *w_ptr = conv_w + (f * K + kk) * E;
                    for (int ee = 0; ee < E; ee++) sum += e_ptr[ee] * w_ptr[ee];
                }
                out_f[t * F] = sum > 0 ? sum : 0;
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int t = 0; t < T; t++) {
                float v = conv_out[t * F + f];
                if (v > mx) mx = v;
            }
            pool[f] = mx;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * lin_w[f * C + c];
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