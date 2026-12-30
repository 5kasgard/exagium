```hypothesis
Family: label-linear-diff. Adds 63 first-difference features to the 64 raw bytes, then trains a linear model. Spike anomalies produce large localized differences; level shifts produce consistent differences; frequency changes alter difference patterns. The linear model on differences captures these with minimal extra cost (63 extra table lookups per item). If dev accuracy does not improve over label-linear, the hypothesis fails.
```

```python
"""label-linear-diff: Linear model on raw bytes and first differences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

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
    C = card["classes"]
    d_orig = X.shape[1]
    d_diff = d_orig - 1
    # Compute differences
    diff_X = X[:, 1:].astype(np.int16) - X[:, :-1].astype(np.int16)  # (n, d_diff)
    diff_idx = diff_X + 255  # shift to 0..510
    # Compute mean/std for original features
    mu_orig = X.mean(axis=0).astype(np.float64)
    sd_orig = X.std(axis=0).astype(np.float64)
    sd_orig[sd_orig == 0] = 1.0
    # Compute mean/std for diff features
    mu_diff = diff_X.mean(axis=0).astype(np.float64)
    sd_diff = diff_X.std(axis=0).astype(np.float64)
    sd_diff[sd_diff == 0] = 1.0
    # Build encoding matrices
    enc_orig = []
    for j in range(d_orig):
        vals = np.arange(256, dtype=np.float64)
        E = ((vals - mu_orig[j]) / sd_orig[j])[:, None]  # (256,1)
        enc_orig.append(E.astype(np.float32))
    enc_diff = []
    for j in range(d_diff):
        vals = np.arange(-255, 256, dtype=np.float64)  # 511 values
        E = ((vals - mu_diff[j]) / sd_diff[j])[:, None]
        enc_diff.append(E.astype(np.float32))
    # Build design matrix Z
    n = X.shape[0]
    Z_list = []
    for j in range(d_orig):
        Z_list.append(enc_orig[j][X[:, j]])  # (n,1)
    for j in range(d_diff):
        Z_list.append(enc_diff[j][diff_idx[:, j]])  # (n,1)
    Z = np.concatenate(Z_list, axis=1).astype(np.float32)  # (n, d_orig+d_diff)
    k = Z.shape[1]
    # Initialize weights
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Softmax gradient
            S = z @ W1 + b1
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            # Gradients
            grad_W1 = z.T @ g + L2 * W1
            grad_b1 = g.sum(0)
            grads = [grad_W1, grad_b1]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # Build lookup tables for inference
    tables_orig = []
    for j in range(d_orig):
        tables_orig.append(enc_orig[j] @ W1[j:j+1, :])  # (256, C)
    tables_diff = []
    for j in range(d_diff):
        tables_diff.append(enc_diff[j] @ W1[d_orig+j:d_orig+j+1, :])  # (511, C)
    # Write weights.bin
    magic = 0x4449464C  # "LFID"
    header = struct.pack("<4i", magic, d_orig, d_diff, C)
    out = header
    for j in range(d_orig):
        out += tables_orig[j].astype("<f4").tobytes()
    for j in range(d_diff):
        out += tables_diff[j].astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-linear-diff: linear model on raw bytes and first differences.
 * ./infer weights.bin in.rec N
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
    if (nw < 16 || hd[0] != 0x4449464C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d_orig = hd[1], d_diff = hd[2], C = hd[3];
    if (C != 2 || d_orig != 64 || d_diff != 63) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16L + 4L * ((long)d_orig * 256 * C + (long)d_diff * 511 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *tables_orig = (const float *)(hd + 4);
    const float *tables_diff = tables_orig + (long)d_orig * 256 * C;
    const float *bias = tables_diff + (long)d_diff * 511 * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float score[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d_orig) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d_orig); return 3; }
        score[0] = bias[0];
        score[1] = bias[1];
        // Original features
        for (int j = 0; j < d_orig; j++) {
            const float *t = tables_orig + ((long)j * 256 + xi[j]) * C;
            score[0] += t[0];
            score[1] += t[1];
        }
        // Diff features
        for (int j = 0; j < d_diff; j++) {
            int16_t diff = (int16_t)xi[j+1] - (int16_t)xi[j];
            int idx = diff + 255; // 0..510
            if (idx < 0 || idx > 510) { fprintf(stderr, "diff index out of range\n"); return 3; }
            const float *t = tables_diff + ((long)j * 511 + idx) * C;
            score[0] += t[0];
            score[1] += t[1];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```