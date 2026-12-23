```hypothesis
The anomaly task consists of 64-sample quantized sinusoids where 10% of windows contain a localized anomaly (spike, level shift, or frequency change). A linear model on per-position z-scored bytes cannot easily capture phase-invariant pattern deviations. A tiny 1D CNN with 16 filters of kernel size 5, ReLU, global max pooling, and a linear head learns local feature detectors that are translation-insensitive and sensitive to transient anomalies. With ~260 parameters it adds negligible inference cost. If dev accuracy does not exceed label-linear by ≥1%, the family fails to justify its complexity.
```

```python
"""label-conv1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position z-score -> Conv1d(1->16, k=5, valid) -> ReLU -> GlobalMaxPool -> Linear(16->2).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(80, ceil(600000/n))."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 80
OUT_CH = 16
KERNEL = 5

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
    assert d == 64 and C == 2 and all(t == "ordinal" for t in card["input"]["types"])

    rng = np.random.default_rng(SEED)

    # per-position z-score statistics
    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    X = ((X_bytes.astype(np.float32) - mean) / std).astype(np.float32)  # (n, d)
    n = X.shape[0]

    # parameters
    # conv weight: (out_ch, kernel)
    W_conv = (rng.normal(0, math.sqrt(2.0 / KERNEL), (OUT_CH, KERNEL)).astype(np.float32))
    b_conv = np.zeros(OUT_CH, np.float32)
    # fc weight: (C, OUT_CH)
    W_fc = (rng.normal(0, math.sqrt(2.0 / OUT_CH), (C, OUT_CH)).astype(np.float32))
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Xb):
        # Xb: (B, d)
        B = Xb.shape[0]
        # conv valid: output length L = d - KERNEL + 1
        L = d - KERNEL + 1
        conv_out = np.zeros((B, OUT_CH, L), np.float32)
        for c in range(OUT_CH):
            for t in range(L):
                conv_out[:, c, t] = Xb[:, t:t+KERNEL] @ W_conv[c] + b_conv[c]
        h = np.maximum(conv_out, 0)  # ReLU
        pool = h.max(axis=2)  # (B, OUT_CH)
        logits = pool @ W_fc.T + b_fc  # (B, C)
        return conv_out, h, pool, logits

    def loss_grad(logits, yb):
        # softmax cross-entropy gradient
        B = logits.shape[0]
        max_log = logits.max(axis=1, keepdims=True)
        exp_log = np.exp(logits - max_log)
        probs = exp_log / exp_log.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return probs / B  # (B, C)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            B = Xb.shape[0]
            # forward
            conv_out, h, pool, logits = forward(Xb)
            # loss gradient
            g_logits = loss_grad(logits, yb)  # (B, C)
            # backward fc
            g_W_fc = g_logits.T @ pool + L2 * W_fc
            g_b_fc = g_logits.sum(axis=0)
            g_pool = g_logits @ W_fc  # (B, OUT_CH)
            # backward pool (max)
            g_h = np.zeros_like(h)
            for b in range(B):
                for c in range(OUT_CH):
                    t_max = np.argmax(h[b, c])
                    g_h[b, c, t_max] = g_pool[b, c]
            # backward ReLU
            g_h[conv_out <= 0] = 0.0
            # backward conv
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            for c in range(OUT_CH):
                for t in range(d - KERNEL + 1):
                    g_W_conv[c] += (Xb[:, t:t+KERNEL].T @ g_h[:, c, t])
                    g_b_conv[c] += g_h[:, c, t].sum()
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

    # save weights
    # magic: 0x434F4E56 ('CONV')
    # int32: d, KERNEL, OUT_CH, C
    # float32: mean[d], std[d]
    # float32: W_conv[OUT_CH][KERNEL], b_conv[OUT_CH]
    # float32: W_fc[C][OUT_CH], b_fc[C]
    header = struct.pack("<5i", 0x434F4E56, d, KERNEL, OUT_CH, C)
    body = (mean.tobytes() + std.tobytes() +
            W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() + b_fc.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weight format (little-endian):
 *   uint32 magic=0x434F4E56, int32 d, KERNEL, OUT_CH, C
 *   float32 mean[d], std[d]
 *   float32 W_conv[OUT_CH][KERNEL], b_conv[OUT_CH]
 *   float32 W_fc[C][OUT_CH], b_fc[C] */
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
    int d = hd[1], KERNEL = hd[2], OUT_CH = hd[3], C = hd[4];
    if (d != 64 || KERNEL != 5 || OUT_CH != 16 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }

    size_t expected = 20
        + 4L * d * 2                       // mean, std
        + 4L * OUT_CH * KERNEL             // W_conv
        + 4L * OUT_CH                      // b_conv
        + 4L * C * OUT_CH                  // W_fc
        + 4L * C;                          // b_fc
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)OUT_CH * KERNEL;
    const float *W_fc = b_conv + OUT_CH;
    const float *b_fc = W_fc + (long)C * OUT_CH;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(OUT_CH * (d - KERNEL + 1) * sizeof(float));
    float *pool = malloc(OUT_CH * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    int L = d - KERNEL + 1;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) x_norm[j] = (xi[j] - mean[j]) / std[j];

        // conv + ReLU + global max pool
        for (int c = 0; c < OUT_CH; c++) {
            float max_val = -1e30f;
            for (int t = 0; t < L; t++) {
                float sum = b_conv[c];
                for (int kk = 0; kk < KERNEL; kk++) sum += x_norm[t + kk] * W_conv[c * KERNEL + kk];
                float val = sum > 0 ? sum : 0;
                if (val > max_val) max_val = val;
            }
            pool[c] = max_val;
        }

        // fc
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int u = 0; u < OUT_CH; u++) sum += pool[u] * W_fc[c * OUT_CH + u];
            logits[c] = sum;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```