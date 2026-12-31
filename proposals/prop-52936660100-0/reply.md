```hypothesis
Family: label-diff-linear. It extends label-linear by adding first-difference features (current byte minus previous byte) at each position, giving the linear model direct access to local changes. This should help detect spikes (large single-step differences), level shifts (sustained difference changes), and frequency changes (altered difference patterns). If dev accuracy does not improve over label-linear, the hypothesis fails – the anomalies are either already captured by per-position byte values or the differences add only noise.
```

```python
"""label-diff-linear: linear model on bytes + first differences per position.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x44494646, int32 d,H,C,Dr; float32 T_byte[d][256][C], T_diff[d][Dr][C], bias[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
DIFF_RANGE = 511  # -255..255 shifted by +255
MAGIC = 0x44494646  # "DIFF" little-endian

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
    d = X.shape[1]          # 64
    C = card["classes"]     # 2
    n = X.shape[0]

    # Compute first differences (int16 to hold -255..255)
    diff = np.zeros((n, d), dtype=np.int16)
    diff[:, 0] = 0
    diff[:, 1:] = X[:, 1:].astype(np.int16) - X[:, :-1].astype(np.int16)
    diff += 255  # shift to 0..510

    # Per-position, per-feature z-score statistics
    rng = np.random.default_rng(SEED)
    mu_byte = np.zeros(d, dtype=np.float64)
    sd_byte = np.zeros(d, dtype=np.float64)
    mu_diff = np.zeros(d, dtype=np.float64)
    sd_diff = np.zeros(d, dtype=np.float64)

    for j in range(d):
        v_b = X[:, j].astype(np.float64)
        mu_byte[j] = v_b.mean()
        sd_byte[j] = v_b.std() or 1.0
        v_d = diff[:, j].astype(np.float64)
        mu_diff[j] = v_d.mean()
        sd_diff[j] = v_d.std() or 1.0

    # Build encoding lookup tables: for each position and each possible value, the normalized scalar
    enc_byte = np.zeros((d, 256), dtype=np.float32)
    enc_diff = np.zeros((d, DIFF_RANGE), dtype=np.float32)
    for j in range(d):
        enc_byte[j] = ((np.arange(256) - mu_byte[j]) / sd_byte[j]).astype(np.float32)
        enc_diff[j] = ((np.arange(DIFF_RANGE) - mu_diff[j]) / sd_diff[j]).astype(np.float32)

    # Design matrix Z: n x (2*d)  [byte_0, diff_0, byte_1, diff_1, ...]
    Z = np.empty((n, 2 * d), dtype=np.float32)
    for j in range(d):
        Z[:, 2*j]   = enc_byte[j, X[:, j]]
        Z[:, 2*j+1] = enc_diff[j, diff[:, j]]

    # Linear model (logistic regression) with Adam
    k = 2 * d
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)   # (batch, C)

            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)

            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Convert weights back to per-position lookup tables
    # W shape (2*d, C). For each position j, byte weight at 2*j, diff weight at 2*j+1.
    T_byte = np.zeros((d, 256, C), dtype=np.float32)
    T_diff = np.zeros((d, DIFF_RANGE, C), dtype=np.float32)
    for j in range(d):
        wb = W[2*j]      # (C,)
        wd = W[2*j + 1]  # (C,)
        # Outer product: enc_byte[j][v] * wb[c]
        T_byte[j] = enc_byte[j][:, None] * wb[None, :]
        T_diff[j] = enc_diff[j][:, None] * wd[None, :]

    # Write weights file
    header = struct.pack("<4i", MAGIC, d, 0, C, DIFF_RANGE)
    body = (T_byte.astype("<f4").tobytes() +
            T_diff.astype("<f4").tobytes() +
            b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-diff-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1). */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x44494646) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], Dr = hd[4];
    if (H != 0 || C != 2 || d != 64 || Dr != 511) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * C + (long)d * Dr * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T_byte = (const float *)(hd + 5);
    const float *T_diff = T_byte + (long)d * 256 * C;
    const float *bias   = T_diff + (long)d * Dr * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        score[0] = bias[0]; score[1] = bias[1];
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *tb = T_byte + ((long)j * 256 + v) * C;
            score[0] += tb[0]; score[1] += tb[1];
            int diff = (j == 0) ? 0 : (int)xi[j] - (int)xi[j - 1];
            diff += 255;                 // 0 .. 510
            const float *td = T_diff + ((long)j * Dr + diff) * C;
            score[0] += td[0]; score[1] += td[1];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```