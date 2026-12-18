```hypothesis
Family: label-tconv (tiny 1D CNN with shared byte embedding).  
Why: Anomalies (spike, level shift, frequency change) are local temporal patterns; a convolutional layer with shared weights across time detects them better than per-position linear weights, while staying extremely small.  
Failure signal: If dev accuracy does not exceed label-linear by >0.5% or inference cost exceeds 2× label-linear, the architecture is not justified for this task.
```

```python
"""label-tconv: tiny 1D CNN with shared byte embedding for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: byte embedding (256->E), Conv1d (E->F, kernel K, padding 1), ReLU, global max pool, Linear (F->C).
Fixed hyperparameters: E=8, F=16, K=3. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights format: int32 magic=0x54434E31, d, E, F, K, C; float32 emb[256*E], conv_w[F*E*K], conv_b[F], fc_w[F*C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

E, F, K = 8, 16, 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54434E31  # 'TCN1'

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
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (F, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [emb, conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(Xb):
        # Xb: (B, d) uint8
        B = Xb.shape[0]
        # Embedding lookup
        x = emb[Xb]  # (B, d, E)
        # Pad for convolution (pad 1 on each side)
        x_pad = np.zeros((B, d + 2, E), np.float32)
        x_pad[:, 1:-1, :] = x
        # Conv1d
        conv_out = np.zeros((B, d, F), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, :, f] += x_pad[:, k:k+d, :] @ conv_w[f, :, k].T
        conv_out += conv_b
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global max pool over time
        pool = conv_out.max(axis=1)  # (B, F)
        # Linear
        logits = pool @ fc_w + fc_b  # (B, C)
        return logits, pool, conv_out, x_pad

    def backward(Xb, yb, logits, pool, conv_out, x_pad):
        B = Xb.shape[0]
        # Softmax gradient
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        probs /= B  # (B, C)
        # fc gradients
        grad_fc_w = pool.T @ probs + L2 * fc_w
        grad_fc_b = probs.sum(axis=0)
        # Pool gradient (max pool)
        grad_pool = probs @ fc_w.T  # (B, F)
        # Conv_out gradient (ReLU)
        grad_conv = np.zeros_like(conv_out)
        # Only where conv_out > 0
        mask = conv_out > 0
        # For max pool, gradient goes to max positions
        # We need to know which positions were max. Recompute or store.
        # Simpler: during forward, store argmax. But to save memory, recompute.
        # Since d=64 small, recompute max indices.
        max_idx = conv_out.argmax(axis=1)  # (B, F)
        for b in range(B):
            for f in range(F):
                grad_conv[b, max_idx[b, f], f] = grad_pool[b, f]
        # Conv gradients
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = grad_conv.sum(axis=(0,1))
        grad_x_pad = np.zeros_like(x_pad)
        for f in range(F):
            for k in range(K):
                grad_conv_w[f, :, k] = x_pad[:, k:k+d, :].transpose(0,2,1) @ grad_conv[:, :, f]
                grad_x_pad[:, k:k+d, :] += grad_conv[:, :, f:f+1] @ conv_w[f, :, k:k+1].T
        # Embedding gradients (remove padding)
        grad_emb = np.zeros_like(emb)
        # grad_x_pad[:, 1:-1, :] corresponds to original positions
        grad_x = grad_x_pad[:, 1:-1, :]  # (B, d, E)
        # Accumulate per byte value
        for b in range(B):
            for p in range(d):
                byte_val = Xb[b, p]
                grad_emb[byte_val] += grad_x[b, p]
        grad_emb += L2 * emb  # L2 on embedding
        return [grad_emb, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_bytes[idx], y[idx]
            logits, pool, conv_out, x_pad = forward(Xb)
            grads = backward(Xb, yb, logits, pool, conv_out, x_pad)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    header = struct.pack("<6i", MAGIC, d, E, F, K, C)
    payload = (emb.astype("<f4").tobytes() +
               conv_w.astype("<f4").tobytes() +
               conv_b.astype("<f4").tobytes() +
               fc_w.astype("<f4").tobytes() +
               fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + payload)

if __name__ == "__main__":
    main()
```

```c
/* label-tconv inference: ./infer weights.bin in.rec N
 * 1D CNN: embedding(256->E), Conv1d(E->F, kernel K, pad 1), ReLU, global max pool, Linear(F->C).
 * Weights format: int32 magic=0x54434E31, d, E, F, K, C; float32 emb[256*E], conv_w[F*E*K], conv_b[F], fc_w[F*C], fc_b[C]. */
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
    if (nw < 24 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (C < 1 || C > 256 || K != 3) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 24 + 4L * (256L * E + (long)F * E * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256L * E;
    const float *conv_b = conv_w + (long)F * E * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding + Conv1d with padding 1
        for (int p = 0; p < d; p++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int pos_in = p + kk - 1;
                    if (pos_in >= 0 && pos_in < d) {
                        unsigned char byte_val = xi[pos_in];
                        const float *emb_row = emb + (long)byte_val * E;
                        const float *w_row = conv_w + ((long)f * E + 0) * K + kk;
                        for (int e = 0; e < E; e++) {
                            sum += emb_row[e] * w_row[e * K];
                        }
                    }
                }
                conv_out[(long)p * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int p = 0; p < d; p++) {
                float v = conv_out[(long)p * F + f];
                if (v > maxv) maxv = v;
            }
            pool[f] = maxv;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) {
                sum += pool[f] * fc_w[(long)f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```