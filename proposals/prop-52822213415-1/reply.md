```hypothesis
Family: label-diff-linear (logistic regression on raw bytes + first differences).
Why: Anomalies (spikes, level shifts, frequency changes) create distinctive local patterns in first differences that a linear model on raw bytes cannot capture. Differences turn a spike into a sharp positive-then-negative pair, a level shift into a single large step, and a frequency change into altered oscillation amplitudes. A linear model on 127 features (64 original + 63 diffs) should detect these with minimal extra cost.
Failure signal: Dev accuracy does not exceed label-linear by ≥0.5% (absolute), indicating the linear difference features add no discriminative power.
```
```python
"""label-diff-linear: logistic regression on 64 raw bytes + 63 first differences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x4449464C, n_feat(127), n_cls(2), float32 means[127], stds[127], W[127*2], b[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4449464C  # 'DIFL'
N_FEAT = 127
N_CLS = 2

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
    n, d = X_bytes.shape
    assert d == 64

    # Compute first differences (as int16 to hold -255..255)
    diff = X_bytes[:, 1:].astype(np.int16) - X_bytes[:, :-1].astype(np.int16)  # (n, 63)
    # Concatenate features: 64 raw + 63 diff
    feats = np.empty((n, N_FEAT), dtype=np.float32)
    feats[:, :64] = X_bytes.astype(np.float32)
    feats[:, 64:] = diff.astype(np.float32)

    # Normalize per feature
    means = feats.mean(axis=0)
    stds = feats.std(axis=0)
    stds[stds == 0] = 1.0
    Z = (feats - means) / stds  # (n, 127)

    rng = np.random.default_rng(SEED)
    # Logistic regression weights: W (127, 2), b (2)
    W = (rng.uniform(-1, 1, (N_FEAT, N_CLS)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b = np.zeros(N_CLS, np.float32)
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
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)  # (batch, 2)
            # Gradients
            gW = z.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    out = struct.pack("<3i", MAGIC, N_FEAT, N_CLS)
    out += means.astype("<f4").tobytes()
    out += stds.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-diff-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0 or 1). */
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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x4449464C) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_feat = hd[1], n_cls = hd[2];
    if (n_feat != 127 || n_cls != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 12 + (size_t)n_feat * 4 * 2 + (size_t)n_feat * n_cls * 4 + n_cls * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *means = (const float *)(hd + 3);
    const float *stds = means + n_feat;
    const float *W = stds + n_feat;
    const float *b = W + (size_t)n_feat * n_cls;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[127];
    float score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Raw bytes
        for (int j = 0; j < 64; j++) {
            feat[j] = (xi[j] - means[j]) / stds[j];
        }
        // First differences
        for (int j = 0; j < 63; j++) {
            int diff = xi[j+1] - xi[j];
            feat[64 + j] = (diff - means[64 + j]) / stds[64 + j];
        }

        // Linear score
        score[0] = b[0]; score[1] = b[1];
        for (int f = 0; f < n_feat; f++) {
            float w0 = W[f * 2];
            float w1 = W[f * 2 + 1];
            float val = feat[f];
            score[0] += val * w0;
            score[1] += val * w1;
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```