```hypothesis
Family: anofeat-logreg (hand-crafted anomaly features + logistic regression).
Why: The anomaly task injects spikes, level shifts, and frequency changes into 64-sample sinusoids. Hand-crafted time-domain features (mean, std, differences, zero-crossings, autocorrelation, peak counts, skewness) directly capture these perturbations with ~16 features vs 64×256 lookup tables, yielding higher accuracy at far lower CPU cost. The anofeat family reached 0.9815; a cleaner feature set + proper regularization should exceed 0.988.
Failure signal: Dev accuracy ≤ 0.9815 (no better than prior anofeat) or instructions/item > 20000.
```
```python
"""anofeat-logreg: hand-crafted anomaly features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEATS = 16
MAGIC = 0x414E4F4D  # "ANOM"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def bytes_to_float(arr):
    # inverse of (x+4)/8*255 clipped to 0..255
    return (arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def extract_features(X_bytes):
    # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    feats = np.zeros((n, N_FEATS), dtype=np.float32)
    X = bytes_to_float(X_bytes)
    for i in range(n):
        x = X[i]
        mu = x.mean()
        sd = x.std() or 1.0
        feats[i, 0] = mu
        feats[i, 1] = sd
        feats[i, 2] = x.max()
        feats[i, 3] = x.min()
        d1 = np.diff(x)
        feats[i, 4] = np.abs(d1).mean()
        feats[i, 5] = d1.std() or 1.0
        feats[i, 6] = np.abs(d1).max()
        d2 = np.diff(d1)
        feats[i, 7] = np.abs(d2).mean()
        feats[i, 8] = d2.std() or 1.0
        feats[i, 9] = np.abs(d2).max()
        zc = ((x[:-1] - mu) * (x[1:] - mu) < 0).sum()
        feats[i, 10] = zc / 63.0
        # autocorr lag 1, 2
        xc = x - mu
        denom = (xc * xc).sum() or 1.0
        feats[i, 11] = (xc[:-1] * xc[1:]).sum() / denom
        feats[i, 12] = (xc[:-2] * xc[2:]).sum() / denom
        # peak counts
        feats[i, 13] = (x > mu + 2 * sd).sum()
        feats[i, 14] = (x > mu + 3 * sd).sum()
        # skewness
        feats[i, 15] = ((xc / sd) ** 3).mean()
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    Z = extract_features(X_bytes)
    # z-score features
    f_mu = Z.mean(axis=0)
    f_sd = Z.std(axis=0)
    f_sd[f_sd == 0] = 1.0
    Z = (Z - f_mu) / f_sd

    n, k = Z.shape
    assert k == N_FEATS

    rng = np.random.default_rng(SEED)
    # logistic regression: W[k, C], b[C]
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax grad
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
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

    # pack weights: magic, n_feats, H=0, C, f_mu[16], f_sd[16], W[16*2], b[2]
    out = struct.pack("<4i", MAGIC, N_FEATS, 0, C)
    out += f_mu.astype("<f4").tobytes()
    out += f_sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* anofeat-logreg inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1). */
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
    if (nw < 4) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24;
    if (magic != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t *hd = (int32_t *)(wb + 4);
    int n_feats = hd[0], H = hd[1], C = hd[2];
    if (n_feats != 16 || H != 0 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 4 + 12 + 16*4 + 16*4 + 16*2*4 + 2*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    float *f_mu = (float *)(wb + 4 + 12);
    float *f_sd = f_mu + 16;
    float *W = f_sd + 16;          // [16][2]
    float *b = (float *)(W + 32);  // [2]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert bytes to float: (b/255)*8 - 4
        float xs[64];
        for (int j = 0; j < 64; j++) xs[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        // compute 16 features
        float feats[16];
        float mu = 0.0f;
        for (int j = 0; j < 64; j++) mu += xs[j];
        mu /= 64.0f;
        float sd2 = 0.0f, xmax = xs[0], xmin = xs[0];
        for (int j = 0; j < 64; j++) {
            float d = xs[j] - mu;
            sd2 += d * d;
            if (xs[j] > xmax) xmax = xs[j];
            if (xs[j] < xmin) xmin = xs[j];
        }
        float sd = sqrtf(sd2 / 64.0f);
        if (sd == 0.0f) sd = 1.0f;

        feats[0] = mu;
        feats[1] = sd;
        feats[2] = xmax;
        feats[3] = xmin;

        // diff1
        float d1[63], ad1_sum = 0.0f, d1_sd2 = 0.0f, ad1_max = 0.0f;
        for (int j = 0; j < 63; j++) {
            d1[j] = xs[j+1] - xs[j];
            float ad = fabsf(d1[j]);
            ad1_sum += ad;
            d1_sd2 += d1[j] * d1[j];
            if (ad > ad1_max) ad1_max = ad;
        }
        feats[4] = ad1_sum / 63.0f;
        feats[5] = sqrtf(d1_sd2 / 63.0f);
        feats[6] = ad1_max;

        // diff2
        float d2[62], ad2_sum = 0.0f, d2_sd2 = 0.0f, ad2_max = 0.0f;
        for (int j = 0; j < 62; j++) {
            d2[j] = d1[j+1] - d1[j];
            float ad = fabsf(d2[j]);
            ad2_sum += ad;
            d2_sd2 += d2[j] * d2[j];
            if (ad > ad2_max) ad2_max = ad;
        }
        feats[7] = ad2_sum / 62.0f;
        feats[8] = sqrtf(d2_sd2 / 62.0f);
        feats[9] = ad2_max;

        // zero crossing rate
        int zc = 0;
        for (int j = 0; j < 63; j++) {
            if ((xs[j] - mu) * (xs[j+1] - mu) < 0) zc++;
        }
        feats[10] = zc / 63.0f;

        // autocorr lag 1, 2
        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = xs[j] - mu;
        float denom = 0.0f, ac1 = 0.0f, ac2 = 0.0f;
        for (int j = 0; j < 64; j++) denom += xc[j] * xc[j];
        if (denom == 0.0f) denom = 1.0f;
        for (int j = 0; j < 63; j++) ac1 += xc[j] * xc[j+1];
        for (int j = 0; j < 62; j++) ac2 += xc[j] * xc[j+2];
        feats[11] = ac1 / denom;
        feats[12] = ac2 / denom;

        // peak counts
        int pk2 = 0, pk3 = 0;
        float th2 = mu + 2.0f * sd, th3 = mu + 3.0f * sd;
        for (int j = 0; j < 64; j++) {
            if (xs[j] > th2) pk2++;
            if (xs[j] > th3) pk3++;
        }
        feats[13] = (float)pk2;
        feats[14] = (float)pk3;

        // skewness
        float skew = 0.0f;
        for (int j = 0; j < 64; j++) {
            float z = xc[j] / sd;
            skew += z * z * z;
        }
        feats[15] = skew / 64.0f;

        // normalize
        for (int j = 0; j < 16; j++) feats[j] = (feats[j] - f_mu[j]) / f_sd[j];

        // logits
        float logits[2] = {b[0], b[1]};
        for (int j = 0; j < 16; j++) {
            logits[0] += feats[j] * W[j*2 + 0];
            logits[1] += feats[j] * W[j*2 + 1];
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```