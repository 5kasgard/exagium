```hypothesis
Family: label-cnn1d (tiny 1D CNN with global max pooling).
Why: Anomalies are local temporal patterns (spikes, step shifts, frequency changes) that a linear per-position model cannot capture. A 1D convolution with 4 filters of width 5 scans the 64-step sequence, ReLU activates on pattern matches, and max-pooling aggregates the strongest response per filter. This adds only ~160 params and ~1.3k multiply-adds per item, far cheaper than an MLP.
Failure signal: If dev accuracy does not exceed label-linear by >1%, the anomalies lack exploitable local structure or the kernel/pooling design is mismatched.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1d(4 filters, kernel=5, pad=2) -> ReLU -> GlobalMaxPool -> Linear(2) -> logits.
Exported weights: magic 0x434E4E31, d, F, K, C; float32 mu[d], sd[d], Wconv[F][K], bconv[F], Wlin[F][C], blin[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
F = 4          # number of filters
K = 5          # kernel size
PAD = K // 2   # padding to keep length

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
    C = card["classes"]
    d = X_bytes.shape[1]
    n = X_bytes.shape[0]
    assert d == 64 and C == 2 and all(t == "ordinal" for t in card["input"]["types"])

    rng = np.random.default_rng(SEED)

    # Per-position normalization (z-score)
    mu = X_bytes.mean(axis=0).astype(np.float32)
    sd = X_bytes.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X = (X_bytes.astype(np.float32) - mu) / sd   # (n, d)

    # Initialize weights
    Wconv = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    bconv = np.zeros(F, np.float32)
    Wlin  = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    blin  = np.zeros(C, np.float32)

    params = [Wconv, bconv, Wlin, blin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        # x: (B, d)
        B = x.shape[0]
        # Conv1d with padding
        xpad = np.pad(x, ((0,0),(PAD,PAD)), mode='constant')  # (B, d+2*pad)
        conv_out = np.zeros((B, d, F), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, :, f] += xpad[:, k:k+d] * Wconv[f, k]
        conv_out += bconv
        h = np.maximum(conv_out, 0)  # ReLU
        pool = h.max(axis=1)         # (B, F)
        logits = pool @ Wlin + blin   # (B, C)
        return logits, pool, h, conv_out

    def loss_grad(logits, y_true):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_true] -= 1.0
        return probs / B  # dL/dlogits

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, pool, h, conv_out = forward(xb)
            g_logits = loss_grad(logits, yb)  # (B, C)

            # Linear grad
            g_Wlin = pool.T @ g_logits + L2 * Wlin
            g_blin = g_logits.sum(axis=0)

            # Pooling grad: max pool -> gradient routed to max positions
            g_pool = g_logits @ Wlin.T  # (B, F)
            g_h = np.zeros_like(h)
            for b in range(BATCH if len(idx) == BATCH else len(idx)):
                for f in range(F):
                    max_pos = np.argmax(h[b, :, f])
                    g_h[b, max_pos, f] = g_pool[b, f]

            # ReLU grad
            g_conv = g_h * (conv_out > 0)

            # Conv grad
            g_Wconv = np.zeros_like(Wconv)
            g_bconv = np.zeros_like(bconv)
            xpad = np.pad(xb, ((0,0),(PAD,PAD)), mode='constant')
            for f in range(F):
                g_bconv[f] = g_conv[:, :, f].sum()
                for k in range(K):
                    g_Wconv[f, k] = (xpad[:, k:k+d] * g_conv[:, :, f]).sum()
            g_Wconv += L2 * Wconv

            grads = [g_Wconv, g_bconv, g_Wlin, g_blin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, d, F, K, C
    header = struct.pack("<5i", 0x434E4E31, d, F, K, C)
    body = (
        mu.astype("<f4").tobytes() +
        sd.astype("<f4").tobytes() +
        Wconv.astype("<f4").tobytes() +
        bconv.astype("<f4").tobytes() +
        Wlin.astype("<f4").tobytes() +
        blin.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weight format: magic 0x434E4E31, int32 d, F, K, C; float32 mu[d], sd[d], Wconv[F][K], bconv[F], Wlin[F][C], blin[C]. */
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
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    int PAD = K / 2;
    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected || d != 64 || C != 2 || F <= 0 || K != 5) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *Wconv = sd + d;
    const float *bconv = Wconv + (long)F * K;
    const float *Wlin = bconv + F;
    const float *blin = Wlin + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) xnorm[j] = (xi[j] - mu[j]) / sd[j];

        // Conv1d with zero padding
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float sum = bconv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - PAD;
                    if (idx >= 0 && idx < d) sum += xnorm[idx] * Wconv[(long)f * K + kk];
                }
                conv_out[(long)t * F + f] = sum > 0 ? sum : 0; // ReLU fused
            }
        }

        // Global max pool per filter
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f];
            for (int t = 1; t < d; t++) {
                float v = conv_out[(long)t * F + f];
                if (v > mx) mx = v;
            }
            pool[f] = mx;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = blin[c];
            for (int f = 0; f < F; f++) sum += pool[f] * Wlin[(long)f * C + c];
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