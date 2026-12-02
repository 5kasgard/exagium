```hypothesis
Family: label-fm (factorization machine, degree 2, low-rank embeddings).
Why: Adult has 14 features, each already quantized to 256 values. A degree-2 FM captures pairwise interactions with O(d·k) parameters and O(d·k) inference, much cheaper than a full polynomial. With k=8 it adds ~32k parameters (vs label-linear's ~14k) and should improve accuracy over the linear baseline while staying fast.
Failure: If dev accuracy ≤ 0.8524 (label-linear) or inference cost exceeds label-linear by >2×.
```

```python
"""label-fm: Factorization Machine (degree 2) for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy.
Weights format (little-endian):
  uint32 magic=0x464D3231, int32 d, int32 k, int32 C
  float32 w0
  float32 w[d][256]          # linear weights per feature value
  float32 v[d][256][k]       # embeddings per feature value
"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
K = 8                # embedding rank
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 256
EPOCHS = 10


def read_recs(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    X_bytes = b"".join(read_recs(sys.argv[2]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in read_recs(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters
    w0 = np.float32(0.0)
    w = rng.normal(0, 0.01, size=(d, 256)).astype(np.float32)
    v = rng.normal(0, 0.01, size=(d, 256, K)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_v, v_v = np.zeros_like(v), np.zeros_like(v)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward(x_batch):
        # x_batch: (B, d) uint8
        B = x_batch.shape[0]
        lin = w0 + np.sum(w[np.arange(d), x_batch.T], axis=0)  # (B,)
        # FM interaction: 0.5 * ( (sum_i v_i)^2 - sum_i v_i^2 )
        emb = v[np.arange(d), x_batch.T]          # (d, B, K)
        sum_emb = np.sum(emb, axis=0)             # (B, K)
        sum_sq = np.sum(emb * emb, axis=0)        # (B, K)
        inter = 0.5 * np.sum(sum_emb * sum_emb - sum_sq, axis=1)  # (B,)
        return lin + inter                        # (B,)

    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-z))

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = len(yb)

            # Forward
            logits = forward(xb)
            probs = sigmoid(logits)
            # Gradient of BCE: (probs - y) / B
            grad_out = (probs - yb).astype(np.float32) / B  # (B,)

            # Gradients
            # w0
            gw0 = np.sum(grad_out)
            # w: for each feature j, value x, add grad_out
            gw = np.zeros_like(w)
            for j in range(d):
                np.add.at(gw[j], xb[:, j], grad_out)
            # v: for each feature j, value x, add grad_out * (sum_emb - emb_j)
            gv = np.zeros_like(v)
            emb = v[np.arange(d), xb.T]          # (d, B, K)
            sum_emb = np.sum(emb, axis=0)        # (B, K)
            for j in range(d):
                diff = (sum_emb - emb[j]) * grad_out[:, None]  # (B, K)
                np.add.at(gv[j], xb[:, j], diff)

            # L2 regularization
            gw += L2 * w
            gv += L2 * v

            t += 1
            # Adam updates
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * (gw0 * gw0)
            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * (gw * gw)
            m_v = beta1 * m_v + (1 - beta1) * gv
            v_v = beta2 * v_v + (1 - beta2) * (gv * gv)

            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            m_v_hat = m_v / (1 - beta1 ** t)
            v_v_hat = v_v / (1 - beta2 ** t)

            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + eps)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + eps)
            v -= LR * m_v_hat / (np.sqrt(v_v_hat) + eps)

    # Write weights
    magic = 0x464D3231  # "FM21"
    out = struct.pack("<4i", magic, d, K, C)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: d bytes (uint8). Output record: 1 byte class (0 or 1).
 * Weights format (little-endian):
 *   uint32 magic=0x464D3231, int32 d, int32 k, int32 C
 *   float32 w0
 *   float32 w[d][256]
 *   float32 v[d][256][k]
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned char *slurp(const char *path, long *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(3); }
    fseek(f, 0, SEEK_END);
    *len = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc(*len ? *len : 1);
    if (fread(buf, 1, *len, f) != (size_t)*len) { fprintf(stderr, "short read %s\n", path); exit(3); }
    fclose(f);
    return buf;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *out_len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = (uint32_t)buf[*pos] | (uint32_t)buf[*pos+1]<<8 | (uint32_t)buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *out_len = k;
    const unsigned char *rec = buf + *pos + 4;
    *pos += 4 + k;
    return rec;
}

static void put_rec(FILE *f, const unsigned char *rec, uint32_t len) {
    unsigned char hdr[4] = {len & 255, (len>>8)&255, (len>>16)&255, (len>>24)&255};
    fwrite(hdr, 1, 4, f);
    fwrite(rec, 1, len, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long wlen, ilen = 0;
    long N = atol(argv[3]);

    unsigned char *wbuf = slurp(argv[1], &wlen);
    unsigned char *ibuf = N ? slurp(argv[2], &ilen) : NULL;

    int32_t *hdr = (int32_t *)wbuf;
    if (wlen < 16 || hdr[0] != 0x464D3231) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], k = hdr[2], C = hdr[3];
    if (C != 2 || d <= 0 || k <= 0) { fprintf(stderr, "bad header\n"); return 3; }

    size_t expected = 16 + 4 + (size_t)d * 256 * 4 + (size_t)d * 256 * k * 4;
    if (wlen != expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", wlen, expected); return 3; }

    const float *p = (const float *)(wbuf + 16);
    const float w0 = *p++;                       // scalar bias
    const float *w = p; p += (size_t)d * 256;    // [d][256]
    const float *v = p;                          // [d][256][k]

    float *sum_emb = malloc((size_t)k * sizeof(float));
    float *sq_emb  = malloc((size_t)k * sizeof(float));
    long ipos = 0;

    for (long i = 0; i < N; i++) {
        uint32_t reclen;
        const unsigned char *rec = next_rec(ibuf, ilen, &ipos, &reclen);
        if ((int)reclen != d) { fprintf(stderr, "record %ld length %u != %d\n", i, reclen, d); return 3; }

        // Linear part
        float score = w0;
        for (int j = 0; j < d; j++) score += w[(size_t)j * 256 + rec[j]];

        // FM interaction: 0.5 * ( (sum v)^2 - sum v^2 )
        memset(sum_emb, 0, k * sizeof(float));
        memset(sq_emb,  0, k * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *emb = v + ((size_t)j * 256 + rec[j]) * k;
            for (int u = 0; u < k; u++) {
                float val = emb[u];
                sum_emb[u] += val;
                sq_emb[u]  += val * val;
            }
        }
        for (int u = 0; u < k; u++) {
            score += 0.5f * (sum_emb[u] * sum_emb[u] - sq_emb[u]);
        }

        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }

    free(sum_emb);
    free(sq_emb);
    return 0;
}
```