```hypothesis
Family: label-anofeat (anomaly-specific feature logistic regression).
Why: The three anomaly types (spike ±8σ, level shift +6σ, frequency change) create sharp signatures in 1st/2nd differences and autocorrelation that are phase-invariant, unlike per-position z-scoring. 17 hand-crafted features capture these with ~200 CPU ops/item.
Failure: If dev accuracy < 0.970 (below featlog 0.9795) or instructions > 5000/item.
```

```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # 'ANOM'
NFEAT = 17


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):
    """X: (n, 64) uint8 -> (n, 17) float32"""
    n = X.shape[0]
    x = X.astype(np.float32)
    feats = np.empty((n, NFEAT), np.float32)
    # 0: mean
    feats[:, 0] = x.mean(axis=1)
    # 1: variance
    feats[:, 1] = x.var(axis=1)
    # first differences (63)
    d1 = x[:, 1:] - x[:, :-1]
    # 2: max d1, 3: min d1, 4: mean|d1|, 5: std d1
    feats[:, 2] = d1.max(axis=1)
    feats[:, 3] = d1.min(axis=1)
    feats[:, 4] = np.abs(d1).mean(axis=1)
    feats[:, 5] = d1.std(axis=1)
    # second differences (62)
    d2 = x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]
    # 6: max d2, 7: min d2, 8: mean|d2|, 9: std d2
    feats[:, 6] = d2.max(axis=1)
    feats[:, 7] = d2.min(axis=1)
    feats[:, 8] = np.abs(d2).mean(axis=1)
    feats[:, 9] = d2.std(axis=1)
    # 10-13: autocorr lag 1,2,4,8
    for idx, lag in enumerate([1, 2, 4, 8]):
        num = np.sum(x[:, :-lag] * x[:, lag:], axis=1)
        den = np.sum(x * x, axis=1) + 1e-8
        feats[:, 10 + idx] = num / den
    # 14: zero-crossing rate of d1
    zc = np.sum((d1[:, :-1] * d1[:, 1:]) < 0, axis=1)
    feats[:, 14] = zc / d1.shape[1]
    # 15: energy ratio first/second half
    mid = 32
    e1 = np.sum(x[:, :mid] ** 2, axis=1)
    e2 = np.sum(x[:, mid:] ** 2, axis=1) + 1e-8
    feats[:, 15] = e1 / e2
    # 16: range
    feats[:, 16] = x.max(axis=1) - x.min(axis=1)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    rng = np.random.default_rng(SEED)

    Z = extract_features(X)
    n, k = Z.shape
    assert k == NFEAT

    # normalize features using training statistics
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Zn = (Z - mu) / sd

    # logistic regression: single logit for class 1
    w = (rng.uniform(-1, 1, k) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.float32(0.0)
    params = [w, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def sigmoid_grad(logits, yy):
        # logits: (batch,), yy: (batch,) in {0,1}
        p = 1.0 / (1.0 + np.exp(-logits))
        g = p - yy.astype(np.float32)
        return g

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Zn[idx], y[idx]
            logits = z @ w + b
            g = sigmoid_grad(logits, yy)
            grad_w = z.T @ g + L2 * w
            grad_b = g.sum()
            grads = [grad_w, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # absorb normalization into weights: w_eff = w / sd, b_eff = b - sum(w * mu / sd)
    w_eff = (w / sd).astype(np.float32)
    b_eff = np.float32(b - np.sum(w * mu / sd))

    out = struct.pack("<2i", MAGIC, NFEAT)
    out += w_eff.astype("<f4").tobytes()
    out += struct.pack("<f", b_eff)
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1];
    if (F != 17) { fprintf(stderr, "bad feature count %d\n", F); return 3; }
    long expected = 12L + 4L * F;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *w = (const float *)(hd + 2);
    const float b = *(const float *)(w + F);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[17];
    const int D = 64;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }

        // convert to float
        float xf[64];
        for (int j = 0; j < D; j++) xf[j] = (float)xi[j];

        // 0: mean
        float sum = 0.0f;
        for (int j = 0; j < D; j++) sum += xf[j];
        feats[0] = sum / D;

        // 1: variance
        float var = 0.0f;
        for (int j = 0; j < D; j++) { float d = xf[j] - feats[0]; var += d * d; }
        feats[1] = var / D;

        // first differences
        float d1[63];
        for (int j = 0; j < 63; j++) d1[j] = xf[j+1] - xf[j];
        // 2: max d1, 3: min d1, 4: mean|d1|, 5: std d1
        float max_d1 = d1[0], min_d1 = d1[0], sum_abs_d1 = 0.0f, sum_d1 = 0.0f;
        for (int j = 0; j < 63; j++) {
            if (d1[j] > max_d1) max_d1 = d1[j];
            if (d1[j] < min_d1) min_d1 = d1[j];
            sum_abs_d1 += fabsf(d1[j]);
            sum_d1 += d1[j];
        }
        feats[2] = max_d1;
        feats[3] = min_d1;
        feats[4] = sum_abs_d1 / 63.0f;
        float mean_d1 = sum_d1 / 63.0f;
        float var_d1 = 0.0f;
        for (int j = 0; j < 63; j++) { float d = d1[j] - mean_d1; var_d1 += d * d; }
        feats[5] = sqrtf(var_d1 / 63.0f);

        // second differences
        float d2[62];
        for (int j = 0; j < 62; j++) d2[j] = xf[j+2] - 2.0f * xf[j+1] + xf[j];
        // 6: max d2, 7: min d2, 8: mean|d2|, 9: std d2
        float max_d2 = d2[0], min_d2 = d2[0], sum_abs_d2 = 0.0f, sum_d2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            if (d2[j] > max_d2) max_d2 = d2[j];
            if (d2[j] < min_d2) min_d2 = d2[j];
            sum_abs_d2 += fabsf(d2[j]);
            sum_d2 += d2[j];
        }
        feats[6] = max_d2;
        feats[7] = min_d2;
        feats[8] = sum_abs_d2 / 62.0f;
        float mean_d2 = sum_d2 / 62.0f;
        float var_d2 = 0.0f;
        for (int j = 0; j < 62; j++) { float d = d2[j] - mean_d2; var_d2 += d * d; }
        feats[9] = sqrtf(var_d2 / 62.0f);

        // 10-13: autocorr lag 1,2,4,8
        float denom = 0.0f;
        for (int j = 0; j < D; j++) denom += xf[j] * xf[j];
        denom += 1e-8f;
        int lags[4] = {1, 2, 4, 8};
        for (int li = 0; li < 4; li++) {
            int lag = lags[li];
            float num = 0.0f;
            for (int j = 0; j < D - lag; j++) num += xf[j] * xf[j + lag];
            feats[10 + li] = num / denom;
        }

        // 14: zero-crossing rate of d1
        int zc = 0;
        for (int j = 0; j < 62; j++) if (d1[j] * d1[j+1] < 0.0f) zc++;
        feats[14] = (float)zc / 63.0f;

        // 15: energy ratio first/second half
        float e1 = 0.0f, e2 = 0.0f;
        for (int j = 0; j < 32; j++) e1 += xf[j] * xf[j];
        for (int j = 32; j < 64; j++) e2 += xf[j] * xf[j];
        feats[15] = e1 / (e2 + 1e-8f);

        // 16: range
        float xmin = xf[0], xmax = xf[0];
        for (int j = 1; j < D; j++) {
            if (xf[j] < xmin) xmin = xf[j];
            if (xf[j] > xmax) xmax = xf[j];
        }
        feats[16] = xmax - xmin;

        // dot product
        float logit = b;
        for (int f = 0; f < F; f++) logit += feats[f] * w[f];

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```