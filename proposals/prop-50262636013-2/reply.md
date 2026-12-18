```hypothesis
Family: label-conv1d — a tiny 1D CNN (kernel=5, 8 channels, global average pooling + linear head).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that 1D convolutions capture better than per-byte independent features. The model stays tiny (≈2k params) for fast inference.
Failure signal: Dev accuracy ≤ label-linear (≈0.90) or instructions/item > 2× label-linear.
```

```python
"""label-conv1d: 1D CNN for fixed-size byte sequences (anomaly detection).
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Architecture: Input(64) -> Conv1d(1->8, k=5, pad=2) -> ReLU -> GlobalAvgPool -> Linear(8->2)
Export: magic(0x434F4E56), d, k, C_out, C; float32 LE: W_conv[C_out,1,k], b_conv[C_out], W_fc[C,C_out], b_fc[C]"""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH = 3e-3, 1e-4, 64
SAMPLES, MAX_EPOCHS = 600000, 100
KERNEL = 5
CHANNELS = 8
PAD = KERNEL // 2  # 2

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
    assert d == 64 and C == 2 and KERNEL == 5 and CHANNELS == 8

    rng = np.random.default_rng(SEED)
    # Normalize per position (like label-linear) for stability
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    X_norm = ((X - mu) / sd).astype(np.float32)  # (n, d)

    # Initialize weights
    # Conv: (C_out, 1, k)
    W_conv = (rng.uniform(-1, 1, (CHANNELS, 1, KERNEL)) * math.sqrt(6.0 / (1 * KERNEL))).astype(np.float32)
    b_conv = np.zeros(CHANNELS, np.float32)
    # FC: (C, C_out)
    W_fc = (rng.uniform(-1, 1, (C, CHANNELS)) * math.sqrt(6.0 / CHANNELS)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward_batch(xb):  # xb: (b, d)
        b = xb.shape[0]
        # Conv1d with padding
        x_pad = np.pad(xb, ((0,0),(PAD,PAD)), mode='constant')  # (b, d+4)
        # im2col: (b, d, k)
        col = np.lib.stride_tricks.sliding_window_view(x_pad, KERNEL, axis=1)  # (b, d, k)
        # Conv: (b, d, C_out)
        conv_out = np.einsum('bdk,ock->bdo', col, W_conv[:,0,:]) + b_conv  # (b, d, C_out)
        h = np.maximum(conv_out, 0)  # ReLU
        # Global average pool over time
        pooled = h.mean(axis=1)  # (b, C_out)
        # FC
        logits = pooled @ W_fc.T + b_fc  # (b, C)
        return logits, h, pooled

    def softmax_grad(logits, yy):
        # logits: (b, C), yy: (b,)
        b = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(b), yy] -= 1.0
        return (probs / b).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_norm[idx], y[idx]
            logits, h, pooled = forward_batch(xb)
            g = softmax_grad(logits, yb)  # (b, C)

            # Backprop
            # FC grads
            dW_fc = g.T @ pooled + L2 * W_fc
            db_fc = g.sum(axis=0)
            # Pooled grad
            dpooled = g @ W_fc  # (b, C_out)
            # ReLU grad
            dh = dpooled[:, None, :] / d  # (b, 1, C_out) broadcast over time
            dh = dh * (h > 0)  # (b, d, C_out)
            # Conv grads
            # col: (b, d, k), dh: (b, d, C_out) -> dW_conv: (C_out, k)
            col = np.lib.stride_tricks.sliding_window_view(
                np.pad(xb, ((0,0),(PAD,PAD)), mode='constant'), KERNEL, axis=1)
            dW_conv = np.einsum('bdk,bdo->ok', col, dh).astype(np.float32)  # (k, C_out) -> transpose
            dW_conv = dW_conv.T[:, None, :] + L2 * W_conv  # (C_out, 1, k)
            db_conv = dh.sum(axis=(0,1)).astype(np.float32)

            grads = [dW_conv, db_conv, dW_fc, db_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Normalization constants for inference: we need to apply same per-position normalization
    # Store mu, sd as float32 (d each) before conv weights.
    # Format: magic, d, k, C_out, C; mu[d], sd[d], W_conv, b_conv, W_fc, b_fc
    magic = 0x434F4E56  # 'CONV'
    out = struct.pack("<5i", magic, d, KERNEL, CHANNELS, C)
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
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0/1).
 * Weights format: magic(0x434F4E56), d, k, C_out, C; mu[d], sd[d], W_conv[C_out,1,k], b_conv[C_out], W_fc[C,C_out], b_fc[C] (all float32 LE) */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C_out = hd[3], C = hd[4];
    if (d != 64 || k != 5 || C_out != 8 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    int PAD = k / 2;
    long expected = 20L + 4L * (d + d + C_out * k + C_out + C * C_out + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *W_conv = sd + d;                 // [C_out, k]
    const float *b_conv = W_conv + (long)C_out * k;
    const float *W_fc = b_conv + C_out;           // [C, C_out]
    const float *b_fc = W_fc + (long)C * C_out;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xpad = malloc(sizeof(float) * (d + 2 * PAD));
    float *conv_out = malloc(sizeof(float) * d * C_out);
    float *pooled = malloc(sizeof(float) * C_out);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        // Normalize and pad
        for (int j = 0; j < d; j++) {
            xpad[PAD + j] = ((float)xi[j] - mu[j]) / sd[j];
        }
        for (int p = 0; p < PAD; p++) {
            xpad[p] = 0.0f;
            xpad[PAD + d + p] = 0.0f;
        }

        // Conv1d + ReLU
        for (int c = 0; c < C_out; c++) {
            const float *wc = W_conv + c * k;
            float bc = b_conv[c];
            for (int t = 0; t < d; t++) {
                float sum = bc;
                for (int kk = 0; kk < k; kk++) {
                    sum += xpad[t + kk] * wc[kk];
                }
                conv_out[t * C_out + c] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pool
        for (int c = 0; c < C_out; c++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[t * C_out + c];
            pooled[c] = sum / d;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            const float *wfc = W_fc + c * C_out;
            for (int u = 0; u < C_out; u++) sum += pooled[u] * wfc[u];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(xpad); free(conv_out); free(pooled); free(logits);
    if (x) free(x); free(wb);
    return 0;
}
```