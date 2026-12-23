```hypothesis
The family is "label-diff": a linear model on raw bytes plus first and second differences (quantized to 0-255). Anomalies (spikes, level shifts, frequency changes) create sharp signatures in difference space that are linearly separable, while the sinusoid phase variation in raw space requires non-linear separation. The model adds only 2x more features (192 vs 64) and ~2x inference cost, remaining extremely fast. If dev accuracy does not exceed label-linear, the hypothesis fails.
```
```python
"""label-diff: Linear model on raw + first/second differences for temporal anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Expands each 64-byte window to 192 features: raw[64], diff1[64], diff2[64] (quantized to 0-255).
Per-feature z-scored lookup tables + linear classifier (Adam, lr=3e-3, L2=1e-4).
Exported format: magic 0x44494644, d=192, H=0, C=2; float32 T[d][256][C], b1[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x44494644  # "DIFD"
D_RAW = 64
D_TOTAL = 192  # 64 raw + 64 diff1 + 64 diff2
QUANT_OFFSET = 128


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def quantize(arr):
    return np.clip(arr + QUANT_OFFSET, 0, 255).astype(np.uint8)


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D_RAW
    C = card["classes"]
    assert C == 2

    # Load raw data
    raw_recs = records(sys.argv[2])
    X_raw = np.frombuffer(b"".join(raw_recs), dtype=np.uint8).reshape(-1, D_RAW)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_raw.shape[0]

    # Compute differences
    X_raw_f = X_raw.astype(np.int16)
    diff1 = np.zeros((n, D_RAW), dtype=np.int16)
    diff1[:, 1:] = X_raw_f[:, 1:] - X_raw_f[:, :-1]
    diff2 = np.zeros((n, D_RAW), dtype=np.int16)
    diff2[:, 2:] = X_raw_f[:, 2:] - 2 * X_raw_f[:, 1:-1] + X_raw_f[:, :-2]

    # Quantize to 0-255
    X_q1 = quantize(diff1)
    X_q2 = quantize(diff2)

    # Stack features: [raw, diff1, diff2] -> (n, 192)
    X_all = np.concatenate([X_raw, X_q1, X_q2], axis=1).astype(np.uint8)

    # Per-feature z-score encoding tables
    rng = np.random.default_rng(SEED)
    enc = []
    for j in range(D_TOTAL):
        v = X_all[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        enc.append(((np.arange(256) - mu) / sd)[:, None])

    # Build design matrix Z: (n, 192)
    Z = np.concatenate([E[X_all[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)

    # Linear model: W [192, 2], b [2]
    W = (rng.uniform(-1, 1, (D_TOTAL, C)) * math.sqrt(6.0 / D_TOTAL)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Build lookup tables T[192][256][2] = E[j][val] @ W[j]  (for each feature position)
    # Actually: for each position j, for each byte value v, the contribution to logits is enc[j][v] * W[j]
    # Since enc[j] is (256,1) and W[j] is (1,2), outer product gives (256,2)
    T = np.empty((D_TOTAL, 256, C), dtype=np.float32)
    for j in range(D_TOTAL):
        T[j] = (enc[j] @ W[j:j+1]).astype(np.float32)  # (256,1) @ (1,2) -> (256,2)

    # Export
    out = struct.pack("<4i", MAGIC, D_TOTAL, 0, C)
    out += T.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-diff inference: ./infer weights.bin in.rec N
 * Input record: 64 raw bytes. Computes diff1, diff2, quantizes, uses 192 lookup tables.
 * Weights format: magic 0x44494644, d=192, H=0, C=2; float32 T[d][256][C], b1[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static inline int clip255(int v) { return v < 0 ? 0 : (v > 255 ? 255 : v); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x44494644) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 192 || H != 0 || C != 2) { fprintf(stderr, "bad weights dims: d=%d H=%d C=%d\n", d, H, C); return 3; }
    long expected = 16 + 4L * d * 256 * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *b = T + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        scores[0] = b[0]; scores[1] = b[1];

        // Raw features (positions 0-63)
        for (int j = 0; j < 64; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * 2;
            scores[0] += t[0]; scores[1] += t[1];
        }

        // Diff1 features (positions 64-127)
        int prev = xi[0];
        for (int j = 1; j < 64; j++) {
            int diff = xi[j] - prev;
            prev = xi[j];
            int q = clip255(diff + 128);
            const float *t = T + ((long)(64 + j) * 256 + q) * 2;
            scores[0] += t[0]; scores[1] += t[1];
        }
        // j=0 diff1 = 0 -> q=128
        {
            const float *t = T + ((long)64 * 256 + 128) * 2;
            scores[0] += t[0]; scores[1] += t[1];
        }

        // Diff2 features (positions 128-191)
        int prev2 = xi[0], prev1 = xi[1];
        for (int j = 2; j < 64; j++) {
            int diff2 = xi[j] - 2 * prev1 + prev2;
            prev2 = prev1; prev1 = xi[j];
            int q = clip255(diff2 + 128);
            const float *t = T + ((long)(128 + j) * 256 + q) * 2;
            scores[0] += t[0]; scores[1] += t[1];
        }
        // j=0,1 diff2 = 0 -> q=128
        {
            const float *t = T + ((long)128 * 256 + 128) * 2;
            scores[0] += t[0]; scores[1] += t[1];
            t = T + ((long)129 * 256 + 128) * 2;
            scores[0] += t[0]; scores[1] += t[1];
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```