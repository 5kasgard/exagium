```hypothesis
Family: label-featlog (feature-based logistic regression).  
Why: The anomalies are temporal patterns (spike, level shift, frequency change) that are poorly captured by per-position linear models. Ten handcrafted features (mean, std, max, min, max diff, half-window mean diff, zero-crossings, autocorr lag 1/2, high-frequency energy) directly target these patterns. A tiny logistic regression on these features should exceed label-linear accuracy with far fewer parameters and lower CPU cost.  
Failure signal: If dev accuracy ≤ label-linear, the features are insufficient and a learned representation (e.g., 1D conv) is needed.
```

```python
"""label-featlog: feature-based logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Features: 10 handcrafted statistics from the 64-byte window.
Trains a 2-class logistic regression with Adam (lr=3e-3, L2=1e-4, batch=64, epochs≤100).
Weights file: magic 0x46454C31, n_feat (10), n_class (2), float32 W[n_feat*n_class], float32 b[n_class]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454C31  # 'FEL1'
N_FEAT = 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 10) float32 features."""
    n = X_bytes.shape[0]
    # Convert to centered float: x = (byte - 127.5) * (8.0/255.0) ~ original signal in [-4,4]
    # Use float64 for precision, then cast to float32.
    scale = 8.0 / 255.0
    X = (X_bytes.astype(np.float64) - 127.5) * scale  # (n,64)
    feat = np.zeros((n, N_FEAT), dtype=np.float64)

    # 1: mean
    feat[:, 0] = X.mean(axis=1)
    # 2: std
    feat[:, 1] = X.std(axis=1)
    # 3: max
    feat[:, 2] = X.max(axis=1)
    # 4: min
    feat[:, 3] = X.min(axis=1)
    # 5: max absolute consecutive difference
    diff = np.abs(np.diff(X, axis=1))
    feat[:, 4] = diff.max(axis=1)
    # 6: level shift (mean first half - mean second half)
    feat[:, 5] = X[:, :32].mean(axis=1) - X[:, 32:].mean(axis=1)
    # 7: zero crossings of de-meaned signal
    X_dm = X - feat[:, 0:1]
    zc = ((X_dm[:, :-1] * X_dm[:, 1:]) < 0).sum(axis=1)
    feat[:, 6] = zc
    # 8: autocorrelation lag 1
    num = (X_dm[:, :-1] * X_dm[:, 1:]).sum(axis=1)
    den = (X_dm * X_dm).sum(axis=1) + 1e-12
    feat[:, 7] = num / den
    # 9: autocorrelation lag 2
    num2 = (X_dm[:, :-2] * X_dm[:, 2:]).sum(axis=1)
    feat[:, 8] = num2 / den
    # 10: high-frequency energy (sum of squared differences)
    feat[:, 9] = (diff * diff).sum(axis=1)

    return feat.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    Z = compute_features(X_bytes)  # (n, 10)
    n, k = Z.shape
    assert k == N_FEAT

    rng = np.random.default_rng(SEED)
    # Initialize weights
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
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
            scores = z @ W + b
            g = softmax_grad(scores, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights file
    out = struct.pack("<3i", MAGIC, N_FEAT, C)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlog inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights file: magic 0x46454C31, int32 n_feat (10), int32 n_class (2),
 *               float32 W[n_feat*n_class], float32 b[n_class].
 * Computes 10 features from the 64 bytes, then linear scores + bias, argmax. */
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

/* Compute the 10 features from 64 uint8 bytes into float feat[10]. */
static void compute_features(const unsigned char *bytes, float *feat) {
    const float scale = 8.0f / 255.0f;
    float x[64];
    for (int i = 0; i < 64; i++) {
        x[i] = (bytes[i] - 127.5f) * scale;
    }

    // 1: mean
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0f;
    feat[0] = mean;

    // 2: std
    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    feat[1] = sqrtf(var / 64.0f);

    // 3: max, 4: min
    float maxv = x[0], minv = x[0];
    for (int i = 1; i < 64; i++) {
        if (x[i] > maxv) maxv = x[i];
        if (x[i] < minv) minv = x[i];
    }
    feat[2] = maxv;
    feat[3] = minv;

    // 5: max absolute consecutive difference
    float max_diff = 0.0f;
    for (int i = 1; i < 64; i++) {
        float d = fabsf(x[i] - x[i-1]);
        if (d > max_diff) max_diff = d;
    }
    feat[4] = max_diff;

    // 6: level shift (mean first 32 - mean last 32)
    float mean_first = 0.0f, mean_last = 0.0f;
    for (int i = 0; i < 32; i++) mean_first += x[i];
    for (int i = 32; i < 64; i++) mean_last += x[i];
    feat[5] = mean_first / 32.0f - mean_last / 32.0f;

    // De-meaned signal for zero crossings and autocorrelations
    float xdm[64];
    for (int i = 0; i < 64; i++) xdm[i] = x[i] - mean;

    // 7: zero crossings
    int zc = 0;
    for (int i = 1; i < 64; i++) {
        if (xdm[i-1] * xdm[i] < 0.0f) zc++;
    }
    feat[6] = (float)zc;

    // 8: autocorrelation lag 1
    float num1 = 0.0f, den = 0.0f;
    for (int i = 0; i < 63; i++) {
        num1 += xdm[i] * xdm[i+1];
        den += xdm[i] * xdm[i];
    }
    den += xdm[63] * xdm[63];
    feat[7] = (den > 0.0f) ? num1 / den : 0.0f;

    // 9: autocorrelation lag 2
    float num2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        num2 += xdm[i] * xdm[i+2];
    }
    feat[8] = (den > 0.0f) ? num2 / den : 0.0f;

    // 10: high-frequency energy (sum of squared differences)
    float hf = 0.0f;
    for (int i = 1; i < 64; i++) {
        float d = xdm[i] - xdm[i-1];
        hf += d * d;
    }
    feat[9] = hf;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x46454C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_feat = hd[1], n_class = hd[2];
    if (n_feat != 10 || n_class != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * (n_feat * n_class + n_class);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W = (const float *)(hd + 3);
    const float *b = W + n_feat * n_class;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        scores[0] = b[0]; scores[1] = b[1];
        for (int f = 0; f < 10; f++) {
            scores[0] += feat[f] * W[f * 2 + 0];
            scores[1] += feat[f] * W[f * 2 + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```