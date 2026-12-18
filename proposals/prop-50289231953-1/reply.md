```hypothesis
Family: label-diff (linear model on bytes + first/second differences).
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns invisible to per-byte independent features. Explicit difference features let a linear model capture them with only ~3× more weights (189 vs 64), adding negligible CPU cost.
Failure signal: Dev accuracy does not exceed label-linear by ≥0.5% (i.e., temporal linearity is insufficient).
```

```python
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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X_bytes.shape
    assert d == 64

    X = X_bytes.astype(np.float32)
    # Original bytes: per-position z-score
    mu0 = X.mean(axis=0)
    sd0 = X.std(axis=0)
    sd0[sd0 == 0] = 1.0
    f0 = (X - mu0) / sd0  # (n, 64)

    # First differences
    diff1 = X[:, 1:] - X[:, :-1]  # (n, 63)
    mu1 = diff1.mean()
    sd1 = diff1.std() or 1.0
    f1 = (diff1 - mu1) / sd1

    # Second differences
    diff2 = diff1[:, 1:] - diff1[:, :-1]  # (n, 62)
    mu2 = diff2.mean()
    sd2 = diff2.std() or 1.0
    f2 = (diff2 - mu2) / sd2

    Z = np.concatenate([f0, f1, f2], axis=1).astype(np.float32)  # (n, 189)
    n_feat = Z.shape[1]

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (n_feat, C)) * math.sqrt(6.0 / n_feat)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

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

    # Feature normalization constants for inference (flat arrays length n_feat)
    feat_mu = np.concatenate([mu0, np.full(63, mu1, np.float32), np.full(62, mu2, np.float32)]).astype(np.float32)
    feat_sd = np.concatenate([sd0, np.full(63, sd1, np.float32), np.full(62, sd2, np.float32)]).astype(np.float32)

    # Export: magic "DIFF" (0x46464944 LE), d, n_feat, C, feat_mu, feat_sd, W, b
    magic = 0x46464944
    out = struct.pack("<4i", magic, d, n_feat, C)
    out += feat_mu.tobytes()
    out += feat_sd.tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 16 || hd[0] != 0x46464944) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1];          // 64
    int n_feat = hd[2];     // 189
    int C = hd[3];          // 2
    if (C < 1 || C > 256 || d != 64 || n_feat != 189) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    long expected = 16 + 4L * (2 * n_feat + (long)n_feat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mu = (const float *)(hd + 4);
    const float *feat_sd = feat_mu + n_feat;
    const float *W = feat_sd + n_feat;
    const float *b = W + (long)n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *features = malloc(sizeof(float) * n_feat);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // f0: normalized original bytes (64)
        for (int j = 0; j < d; j++) {
            float val = (float)xi[j];
            features[j] = (val - feat_mu[j]) / feat_sd[j];
        }
        // f1: first differences (63)
        for (int j = 0; j < d - 1; j++) {
            float diff = (float)xi[j + 1] - (float)xi[j];
            features[d + j] = (diff - feat_mu[d + j]) / feat_sd[d + j];
        }
        // f2: second differences (62)
        for (int j = 0; j < d - 2; j++) {
            float diff2 = (float)xi[j + 2] - 2.0f * (float)xi[j + 1] + (float)xi[j];
            features[d + 63 + j] = (diff2 - feat_mu[d + 63 + j]) / feat_sd[d + 63 + j];
        }

        // scores = features @ W + b
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int f = 0; f < n_feat; f++) {
                sum += features[f] * W[(long)f * C + c];
            }
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```