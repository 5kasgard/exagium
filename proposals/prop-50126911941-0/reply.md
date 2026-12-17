```hypothesis
Family: label-cnn1d (1D CNN with 8 filters, kernel 3, global max-pool, linear head).
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) that a linear per-position model cannot capture; a tiny CNN with shared weights detects them translation-invariantly. The model has ~200 parameters, trains in seconds, and runs in ~2000 FLOPs/item.
Failure signal: Dev accuracy ≤ label-linear + 0.5% or instructions/item > 2× label-linear.
```

```python
"""label-cnn1d: 1D CNN (8 filters, kernel 3, ReLU, global max-pool, linear) for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Weights format (little-endian):
  uint32 magic=0x434E4E31 ('CNN1'), int32 d=64, int32 F=8, int32 K=3, int32 C=2
  float32 mean[d], float32 std[d]
  float32 W_conv[F][K], float32 b_conv[F]
  float32 W_fc[F][C], float32 b_fc[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-2
L2 = 1e-5
BATCH = 64
EPOCHS = 200
F = 8          # filters
K = 3          # kernel size
PAD = 1        # padding to keep length 64

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X_bytes.mean(axis=0).astype(np.float32)
    sd = X_bytes.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X = ((X_bytes.astype(np.float32) - mu) / sd)  # (n, 64)

    n = X.shape[0]

    # He init for conv
    W_conv = (rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32))
    b_conv = np.zeros(F, np.float32)
    # Xavier for fc
    W_fc = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        # x: (B, 64)
        B = x.shape[0]
        # conv with padding=1
        x_pad = np.pad(x, ((0,0),(1,1)), mode='constant')  # (B, 66)
        conv_out = np.zeros((B, d, F), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, :, f] += x_pad[:, k:k+d] * W_conv[f, k]
        conv_out += b_conv
        h = np.maximum(conv_out, 0)                       # ReLU
        pool = h.max(axis=1)                              # global max pool (B, F)
        logits = pool @ W_fc + b_fc                       # (B, C)
        return logits, pool, h

    def loss_grad(logits, y):
        # softmax cross-entropy gradient
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y] -= 1.0
        return probs / B

    t = 0
    for ep in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, pool, h = forward(xb)
            g_logits = loss_grad(logits, yb)              # (B, C)

            # fc grads
            g_W_fc = pool.T @ g_logits + L2 * W_fc
            g_b_fc = g_logits.sum(axis=0)

            # pool grad (max pool: route gradient to max positions)
            g_pool = g_logits @ W_fc.T                    # (B, F)
            g_h = np.zeros_like(h)
            for b in range(BATCH):
                for f in range(F):
                    max_pos = h[b, :, f].argmax()
                    g_h[b, max_pos, f] = g_pool[b, f]

            # ReLU grad
            g_conv = g_h * (h > 0)

            # conv grads
            x_pad = np.pad(xb, ((0,0),(1,1)), mode='constant')
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = g_conv.sum(axis=(0,1))
            for f in range(F):
                for k in range(K):
                    g_W_conv[f, k] = (x_pad[:, k:k+d] * g_conv[:, :, f]).sum()
            g_W_conv += L2 * W_conv

            grads = [g_W_conv, g_b_conv, g_W_fc, g_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434E4E31
    out = struct.pack("<5i", magic, d, F, K, C)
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
 * Weights format (little-endian):
 *   uint32 magic=0x434E4E31, int32 d=64, int32 F=8, int32 K=3, int32 C=2
 *   float32 mean[d], float32 std[d]
 *   float32 W_conv[F][K], float32 b_conv[F]
 *   float32 W_fc[F][C], float32 b_fc[C] */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 + (size_t)d * 2 * 4 + (size_t)F * K * 4 + (size_t)F * 4 + (size_t)F * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (size_t)F * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv1d with padding=1 (zero pad)
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float acc = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - 1; // K=3, pad=1
                    float w = W_conv[f * K + kk];
                    if (idx >= 0 && idx < d) acc += x_norm[idx] * w;
                }
                conv_out[j * F + f] = acc > 0 ? acc : 0; // ReLU
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float m = conv_out[f];
            for (int j = 1; j < d; j++) {
                float v = conv_out[j * F + f];
                if (v > m) m = v;
            }
            pool[f] = m;
        }

        // fc
        for (int c = 0; c < C; c++) {
            float acc = b_fc[c];
            for (int f = 0; f < F; f++) acc += pool[f] * W_fc[f * C + c];
            logits[c] = acc;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```