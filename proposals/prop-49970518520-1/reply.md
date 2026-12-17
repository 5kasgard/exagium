```hypothesis
Family: label-featlog (feature-based logistic regression). Computes 10 handcrafted statistical features from the 64-byte window (mean, std, min, max, max/mean absolute first/second differences, zero crossings, energy of first differences) followed by a logistic regression classifier. These features directly capture the injected anomalies (spikes, level shifts, frequency changes) with minimal computation. Training uses deterministic Adam on normalized features. If dev accuracy does not exceed label-linear, the feature set is insufficient for this task.
```
```python
import json, math, struct, sys

import numpy as np

# hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
MAGIC = 0x464C4F47  # "FLOG"
F = 10  # number of features


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):
    """X: (n, 64) uint8 -> (n, F) float64"""
    n = X.shape[0]
    feat = np.zeros((n, F), dtype=np.float64)
    x = X.astype(np.float64)
    # 0: mean
    feat[:, 0] = x.mean(axis=1)
    # 1: std
    feat[:, 1] = x.std(axis=1)
    # 2: max
    feat[:, 2] = x.max(axis=1)
    # 3: min
    feat[:, 3] = x.min(axis=1)
    # first differences
    diff1 = x[:, 1:] - x[:, :-1]  # (n, 63)
    abs_diff1 = np.abs(diff1)
    # 4: max absolute first difference
    feat[:, 4] = abs_diff1.max(axis=1)
    # 5: mean absolute first difference
    feat[:, 5] = abs_diff1.mean(axis=1)
    # second differences
    diff2 = x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]  # (n, 62)
    abs_diff2 = np.abs(diff2)
    # 6: max absolute second difference
    feat[:, 6] = abs_diff2.max(axis=1)
    # 7: zero crossings in first difference
    sign = np.sign(diff1)
    zero_cross = ((sign[:, 1:] * sign[:, :-1]) < 0).sum(axis=1)
    feat[:, 7] = zero_cross.astype(np.float64)
    # 8: energy of first difference (mean squared)
    feat[:, 8] = (diff1 ** 2).mean(axis=1)
    # 9: mean absolute second difference
    feat[:, 9] = abs_diff2.mean(axis=1)
    return feat


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # compute features
    Z = compute_features(X)
    # normalize
    mu = Z.mean(axis=0)
    sigma = Z.std(axis=0)
    sigma[sigma == 0] = 1.0
    Z = (Z - mu) / sigma
    Z = Z.astype(np.float32)
    y = y.astype(np.int64)

    rng = np.random.default_rng(SEED)
    # binary logistic regression weights
    w = (rng.uniform(-1, 1, F) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.float32(0.0)
    params = [w, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def sigmoid(z):
        z = np.clip(z, -50, 50)
        return 1.0 / (1.0 + np.exp(-z))

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            logits = z @ w + b
            p = sigmoid(logits)
            # gradient of binary cross-entropy
            grad = p - yy
            dw = (z.T @ grad) / len(yy) + L2 * w
            db = grad.mean()
            grads = [dw.astype(np.float32), np.float32(db)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    out = struct.pack("<2i", MAGIC, F)
    out += mu.astype("<f4").tobytes()
    out += sigma.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-featlog inference: ./infer weights.bin in.rec N
 * Features: mean, std, max, min, max|diff1|, mean|diff1|, max|diff2|, zero_crossings, energy_diff1, mean|diff2|.
 * Logistic regression on normalized features. Output class 0/1. */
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
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    uint32_t F = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    if (magic != 0x464C4F47 || F != 10) { fprintf(stderr, "bad weights magic or F\n"); return 3; }
    size_t expected = 12 + (size_t)F * 4 * 4; // magic(4) + F(4) + mu(F*4) + sigma(F*4) + w(F*4) + b(4)
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mu = (const float *)(wb + 8);
    const float *sigma = mu + F;
    const float *w = sigma + F;
    const float *b = w + F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // 0: mean
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xf[j];
        feat[0] = sum / 64.0f;

        // 1: std
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - feat[0]; var += d * d; }
        feat[1] = sqrtf(var / 64.0f);

        // 2: max, 3: min
        float mx = xf[0], mn = xf[0];
        for (int j = 1; j < 64; j++) { if (xf[j] > mx) mx = xf[j]; if (xf[j] < mn) mn = xf[j]; }
        feat[2] = mx; feat[3] = mn;

        // first differences
        float diff1[63], abs_diff1[63];
        for (int j = 0; j < 63; j++) { diff1[j] = xf[j+1] - xf[j]; abs_diff1[j] = fabsf(diff1[j]); }

        // 4: max |diff1|
        float max_abs_diff1 = abs_diff1[0];
        for (int j = 1; j < 63; j++) if (abs_diff1[j] > max_abs_diff1) max_abs_diff1 = abs_diff1[j];
        feat[4] = max_abs_diff1;

        // 5: mean |diff1|
        float sum_abs_diff1 = 0.0f;
        for (int j = 0; j < 63; j++) sum_abs_diff1 += abs_diff1[j];
        feat[5] = sum_abs_diff1 / 63.0f;

        // second differences
        float diff2[62], abs_diff2[62];
        for (int j = 0; j < 62; j++) { diff2[j] = xf[j+2] - 2.0f * xf[j+1] + xf[j]; abs_diff2[j] = fabsf(diff2[j]); }

        // 6: max |diff2|
        float max_abs_diff2 = abs_diff2[0];
        for (int j = 1; j < 62; j++) if (abs_diff2[j] > max_abs_diff2) max_abs_diff2 = abs_diff2[j];
        feat[6] = max_abs_diff2;

        // 7: zero crossings in diff1
        int zero_cross = 0;
        for (int j = 1; j < 63; j++) {
            float s1 = diff1[j-1], s2 = diff1[j];
            if ((s1 > 0 && s2 < 0) || (s1 < 0 && s2 > 0)) zero_cross++;
        }
        feat[7] = (float)zero_cross;

        // 8: energy of diff1 (mean squared)
        float energy = 0.0f;
        for (int j = 0; j < 63; j++) energy += diff1[j] * diff1[j];
        feat[8] = energy / 63.0f;

        // 9: mean |diff2|
        float sum_abs_diff2 = 0.0f;
        for (int j = 0; j < 62; j++) sum_abs_diff2 += abs_diff2[j];
        feat[9] = sum_abs_diff2 / 62.0f;

        // normalize and compute logit
        float logit = *b;
        for (int f = 0; f < 10; f++) {
            float norm = (feat[f] - mu[f]) / sigma[f];
            logit += norm * w[f];
        }

        // sigmoid threshold at 0.5 -> logit > 0
        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```