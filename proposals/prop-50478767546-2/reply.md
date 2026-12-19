```hypothesis
Family: label-diff-linear. Anomalies (spike, level shift, frequency change) in a sinusoidal signal produce
characteristic signatures in the first-difference domain: a spike gives a sharp positive/negative pair, a level
shift gives a single large step, and a frequency change alters the local oscillation pattern. A linear classifier
on standardized first differences (63 features) captures these with far fewer parameters (63×2 vs 64×256×2) and
less compute per item than label-linear's per-byte tables. If dev accuracy does not exceed label-linear by at least
0.5% (absolute), the hypothesis fails.
```
```python
"""label-diff-linear: linear classifier on standardized first differences of the 64-byte window.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights format (little-endian):
  uint32 magic = 0x4449464C  ("DIFL")
  int32  d = 63               (number of difference features)
  int32  H = 0                (no hidden layer)
  int32  C = 2                (classes)
  float32 mean[d]
  float32 std[d]
  float32 W[d*C]              (row-major: d rows, C cols)
  float32 b[C]
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4449464C  # "DIFL"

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
    d = X.shape[1] - 1  # 63 first differences

    # compute first differences
    Xf = X.astype(np.float32)
    diff = Xf[:, 1:] - Xf[:, :-1]          # (n, 63)

    # standardize per feature
    mean = diff.mean(axis=0, dtype=np.float64).astype(np.float32)
    std  = diff.std(axis=0,  dtype=np.float64).astype(np.float32)
    std[std == 0] = 1.0
    Z = (diff - mean) / std                 # (n, 63)

    n, k = Z.shape
    rng = np.random.default_rng(SEED)

    # linear softmax weights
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
            # softmax gradient
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)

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

    # pack weights
    out = struct.pack("<4i", MAGIC, d, 0, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-diff-linear inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte (class 0 or 1) per record.
 * Weights format: magic(0x4449464C), d=63, H=0, C=2, mean[63], std[63], W[63*2], b[2] (all float32 LE). */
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, (k>>8)&255, (k>>16)&255, (k>>24)&255};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hd = (uint32_t*)wb;
    if (hd[0] != 0x4449464C) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int)hd[1], H = (int)hd[2], C = (int)hd[3];
    if (d != 63 || H != 0 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 16 + (size_t)d*4*2 + (size_t)d*C*4 + (size_t)C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float*)(wb + 16);
    const float *std  = mean + d;
    const float *W    = std + d;
    const float *b    = W + (size_t)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float diff[63], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute first differences and standardize
        for (int j = 0; j < d; j++) {
            float val = (float)(xi[j+1] - xi[j]);
            diff[j] = (val - mean[j]) / std[j];
        }

        // linear scores
        score[0] = b[0]; score[1] = b[1];
        for (int j = 0; j < d; j++) {
            score[0] += diff[j] * W[j*2 + 0];
            score[1] += diff[j] * W[j*2 + 1];
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```