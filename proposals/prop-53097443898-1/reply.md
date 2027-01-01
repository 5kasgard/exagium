```hypothesis
The anomaly task involves local temporal patterns (spikes, level shifts, frequency changes) that a linear per‑byte model cannot capture well. A tiny 1D CNN with 16 filters of kernel size 5, followed by global max‑pooling and a linear layer, can learn shift‑invariant detectors for these anomalies. It adds only ~5k multiply‑adds per item (vs. ~16k for label‑linear’s full lookup) and should raise dev accuracy by >0.5 %. If dev accuracy does not beat label‑linear by at least 0.5 %, the extra complexity is not justified.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed‑size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per‑position byte normalization (z‑score) -> 16 filters, kernel 5, ReLU
-> global max pool -> linear (2 classes). Trained with Adam, L2 1e‑4, batch 64, 30 epochs.
Weights layout: magic 0x434E4E31, d, H, C, K; float32 norm[d][256]; W1[H][K]; b1[H]; W2[H][C]; b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 30
H, K = 16, 5          # 16 filters, kernel size 5
MAGIC = 0x434E4E31    # 'CNN1'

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
    d, C = X.shape[1], card["classes"]
    assert d == 64 and C == 2 and K <= d

    rng = np.random.default_rng(SEED)

    # per‑position normalization tables
    norm = np.zeros((d, 256), dtype=np.float32)
    for j in range(d):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        norm[j] = ((np.arange(256, dtype=np.float64) - mu) / sd).astype(np.float32)

    # normalized training data
    Z = np.stack([norm[j, X[:, j]] for j in range(d)], axis=1)   # (n, d)
    n = Z.shape[0]

    # parameters
    W1 = (rng.normal(0, math.sqrt(2.0 / K), (H, K)).astype(np.float32))   # (H, K)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32))   # (H, C)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(z):
        # z: (B, d)
        # conv: (B, H, d-K+1)
        conv_out = np.zeros((z.shape[0], H, d - K + 1), dtype=np.float32)
        for h in range(H):
            for p in range(d - K + 1):
                conv_out[:, h, p] = z[:, p:p+K] @ W1[h] + b1[h]
        conv_out = np.maximum(conv_out, 0)               # ReLU
        pooled = conv_out.max(axis=2)                    # (B, H)
        scores = pooled @ W2 + b2                        # (B, C)
        return scores, conv_out, pooled

    def backward(z, yy, scores, conv_out, pooled):
        B = z.shape[0]
        # softmax gradient
        P = np.exp(scores - scores.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(B), yy] -= 1.0
        P /= B
        # grad W2, b2
        gW2 = pooled.T @ P + L2 * W2
        gb2 = P.sum(axis=0)
        # grad pooled
        gpooled = P @ W2.T
        # grad conv_out (ReLU + max pool)
        gconv = np.zeros_like(conv_out)
        for h in range(H):
            max_pos = conv_out[:, h, :].argmax(axis=1)
            for b in range(B):
                if conv_out[b, h, max_pos[b]] > 0:
                    gconv[b, h, max_pos[b]] = gpooled[b, h]
        # grad W1, b1
        gW1 = np.zeros_like(W1)
        gb1 = np.zeros_like(b1)
        for h in range(H):
            for p in range(d - K + 1):
                gW1[h] += (z[:, p:p+K].T @ gconv[:, h, p]).astype(np.float32)
                gb1[h] += gconv[:, h, p].sum()
        gW1 += L2 * W1
        return [gW1, gb1, gW2, gb2]

    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            scores, conv_out, pooled = forward(z)
            grads = backward(z, yy, scores, conv_out, pooled)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<5i", MAGIC, d, H, C, K)
    out += norm.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], K = hd[4];
    if (d != 64 || C != 2 || K != 5 || H != 16) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L*d*256 + 4L*(H*K + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *norm = (const float *)(hd + 5);
    const float *W1 = norm + (long)d*256;
    const float *b1 = W1 + (long)H*K;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(d * sizeof(float));
    float *conv = malloc(H * (d - K + 1) * sizeof(float));
    float *pooled = malloc(H * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) z[j] = norm[(long)j*256 + xi[j]];

        // conv + ReLU
        int out_len = d - K + 1;
        for (int h = 0; h < H; h++) {
            const float *w = W1 + (long)h*K;
            float bias = b1[h];
            for (int p = 0; p < out_len; p++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) sum += z[p+kk] * w[kk];
                conv[(long)h*out_len + p] = sum > 0 ? sum : 0;
            }
        }

        // global max pool
        for (int h = 0; h < H; h++) {
            float mx = -1e30f;
            for (int p = 0; p < out_len; p++) {
                float v = conv[(long)h*out_len + p];
                if (v > mx) mx = v;
            }
            pooled[h] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += pooled[h] * W2[(long)h*C + c];
            scores[c] = sum;
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```