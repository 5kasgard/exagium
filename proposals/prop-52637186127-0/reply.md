```hypothesis
Family: label-diff (logistic regression on raw samples + first differences).
Why: Anomalies (spike, level shift, frequency change) manifest as local discontinuities or altered slopes; first differences make these salient to a linear model without hidden layers.
Failure: If dev accuracy does not exceed label-linear by ≥0.5 pp, the handcrafted features add no value.
```
```python
"""label-diff: logistic regression on 64 raw samples + 63 first differences (127 features).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x44494646, n_feat(127), n_class(2), mean[127], std[127], W[127*2], b[2] (all float32 LE)."""
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x44494646  # "DIFF"
N_FEAT = 127  # 64 raw + 63 diff
N_CLASS = 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 127) float32"""
    # dequantize: (byte/255)*8 - 4
    x = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0  # (n,64)
    diff = x[:, 1:] - x[:, :-1]  # (n,63)
    return np.concatenate([x, diff], axis=1).astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X = extract_features(X_bytes)  # (n, 127)
    n, d = X.shape
    assert d == N_FEAT

    # standardize on all training data
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    Z = ((X - mean) / std).astype(np.float32)

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (d, N_CLASS)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(N_CLASS, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, y_idx):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    out = struct.pack("<3i", MAGIC, N_FEAT, N_CLASS)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-diff inference: ./infer weights.bin in.rec N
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
    if (nw < 12) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x44494646 || hdr[1] != 127 || hdr[2] != 2) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    const float *mean = (const float *)(hdr + 3);
    const float *std = mean + 127;
    const float *W = std + 127;
    const float *b = W + 127 * 2;
    long expected = 12 + 127*4*2 + 127*2*4 + 2*4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[127], score[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        /* dequantize and compute features */
        float raw[64];
        for (int j = 0; j < 64; j++) raw[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        for (int j = 0; j < 64; j++) feat[j] = (raw[j] - mean[j]) / std[j];
        for (int j = 0; j < 63; j++) feat[64 + j] = (raw[j+1] - raw[j] - mean[64+j]) / std[64+j];
        /* linear logits */
        score[0] = b[0]; score[1] = b[1];
        for (int f = 0; f < 127; f++) {
            score[0] += feat[f] * W[f * 2 + 0];
            score[1] += feat[f] * W[f * 2 + 1];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```