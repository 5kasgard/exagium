```hypothesis
Family: tsmlp (time-series MLP on handcrafted features). The 64-byte windows are noisy sinusoids; anomalies are spikes, level shifts, or frequency changes. A small set of statistical features (mean, std, max diff, half-window mean diff, autocorr, zero-crossings) captures these distortions better than per-byte lookup tables. A tiny MLP (8→16→2) on these features should exceed linear accuracy with far fewer operations. Failure would be dev accuracy ≤ label-linear (≈0.9695) or instructions/item not substantially lower.
```

```python
"""tsmlp: time-series MLP on handcrafted features for anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Features (8): mean, std, max, min, half-mean-diff, max-consecutive-diff, autocorr-lag1, zero-crossings.
MLP: 8 -> 16 ReLU -> 2 softmax. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights file: magic 0x54534D4C, d=8, H=16, C=2; float32 feat_mu[8], feat_sd[8], W1[8][16], b1[16], W2[16][2], b2[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
D_FEAT, H, C = 8, 16, 2
MAGIC = 0x54534D4C  # 'TSML'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, D_FEAT), dtype=np.float32)
    x = X.astype(np.float32)
    f[:, 0] = x.mean(axis=1)                       # mean
    f[:, 1] = x.std(axis=1)                        # std
    f[:, 2] = x.max(axis=1)                        # max
    f[:, 3] = x.min(axis=1)                        # min
    f[:, 4] = x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1)  # half-mean-diff
    diff = np.abs(x[:, 1:] - x[:, :-1])
    f[:, 5] = diff.max(axis=1)                     # max-consecutive-diff
    # autocorr lag1
    xm = x - f[:, 0:1]
    num = (xm[:, :-1] * xm[:, 1:]).sum(axis=1)
    den = (xm * xm).sum(axis=1) + 1e-8
    f[:, 6] = num / den
    # zero-crossings after removing mean
    signs = np.sign(xm)
    # zero crossing when sign changes and neither is zero (but zero unlikely)
    zc = ((signs[:, :-1] * signs[:, 1:]) < 0).sum(axis=1)
    f[:, 7] = zc.astype(np.float32)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # compute features
    F = compute_features(X_bytes)
    n, d = F.shape
    assert d == D_FEAT

    # normalize features
    mu = F.mean(axis=0)
    sd = F.std(axis=0) + 1e-8
    Z = (F - mu) / sd
    Z = Z.astype(np.float32)

    rng = np.random.default_rng(SEED)
    # init weights
    W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # softmax grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = g @ W2.T
            gh[a <= 0] = 0.0  # ReLU mask
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<4i", MAGIC, d, H, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* tsmlp infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1).
 * Weights format: magic 0x54534D4C, d=8, H=16, C=2; float32 mu[8], sd[8], W1[8][16], b1[16], W2[16][2], b2[2]. */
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
    if (nw < 16 || hd[0] != 0x54534D4C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 8 || H != 16 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4L * (2 * d + d * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *W1 = sd + d;
    const float *b1 = W1 + d * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[8], z[8], h[16], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute features
        float sum = 0.0f, sum2 = 0.0f;
        float maxv = -1e9, minv = 1e9;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            sum += v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        float mean = sum / 64.0f;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j] - mean;
            sum2 += v * v;
        }
        float std = sqrtf(sum2 / 64.0f);

        float sum_first = 0.0f, sum_last = 0.0f;
        for (int j = 0; j < 32; j++) sum_first += xi[j];
        for (int j = 32; j < 64; j++) sum_last += xi[j];
        float half_diff = (sum_first - sum_last) / 32.0f;

        float max_diff = 0.0f;
        for (int j = 1; j < 64; j++) {
            float d = fabsf((float)xi[j] - (float)xi[j - 1]);
            if (d > max_diff) max_diff = d;
        }

        float num = 0.0f, den = 0.0f;
        for (int j = 0; j < 63; j++) {
            float v1 = (float)xi[j] - mean;
            float v2 = (float)xi[j + 1] - mean;
            num += v1 * v2;
            den += v1 * v1;
        }
        den += 1e-8f;
        float autocorr = num / den;

        int zc = 0;
        float prev = (float)xi[0] - mean;
        for (int j = 1; j < 64; j++) {
            float cur = (float)xi[j] - mean;
            if (prev * cur < 0) zc++;
            prev = cur;
        }

        feat[0] = mean; feat[1] = std; feat[2] = maxv; feat[3] = minv;
        feat[4] = half_diff; feat[5] = max_diff; feat[6] = autocorr; feat[7] = (float)zc;

        // normalize
        for (int j = 0; j < 8; j++) z[j] = (feat[j] - mu[j]) / sd[j];

        // MLP forward
        for (int u = 0; u < H; u++) {
            float acc = b1[u];
            for (int j = 0; j < 8; j++) acc += z[j] * W1[j * H + u];
            h[u] = acc > 0 ? acc : 0;
        }
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int u = 0; u < H; u++) acc += h[u] * W2[u * C + c];
            logits[c] = acc;
        }
        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```