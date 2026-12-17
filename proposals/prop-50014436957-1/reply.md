```hypothesis
Family: label-tstat (temporal statistics + small MLP).
Why: Anomalies (spikes, level shifts, frequency changes) manifest strongly in derivative statistics (max |diff|, zero crossings, autocorrelation) which are translation-invariant. A small MLP on 14 handcrafted features captures non-linear interactions (e.g., spike = high max_diff1 AND high max_diff2) more efficiently than per-position linear weights on 64 bytes.
Failure: Dev accuracy ≤ label-linear baseline, or CPU cost per item > 2× label-linear.
```
```python
"""label-tstat: temporal statistics + 1-hidden-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports: magic, d, n_feat, H, C; float32 feat_mean[n_feat], feat_std[n_feat];
W1[n_feat*H], b1[H], W2[H*C], b2[C] (all row-major)."""
import json, math, struct, sys

import numpy as np

H = 16
N_FEAT = 14
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8
    n, d = X.shape
    assert d == 64
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    Xf = X.astype(np.float32)
    for i in range(n):
        x = Xf[i]
        # 1: mean
        mu = x.mean()
        # 2: std
        sd = x.std()
        # 3: range
        rng = x.max() - x.min()
        # diff1 (63)
        d1 = x[1:] - x[:-1]
        # 4: mean |d1|
        mad1 = np.abs(d1).mean()
        # 5: std d1
        sd1 = d1.std()
        # 6: max |d1|
        mxd1 = np.abs(d1).max()
        # diff2 (62)
        d2 = d1[1:] - d1[:-1]
        # 7: mean |d2|
        mad2 = np.abs(d2).mean()
        # 8: std d2
        sd2 = d2.std()
        # 9: max |d2|
        mxd2 = np.abs(d2).max()
        # 10: zero crossings of d1
        zc = ((d1[:-1] * d1[1:]) < 0).sum()
        # 11: autocorr d1 lag 1
        denom = (d1 * d1).sum() + 1e-8
        ac1 = (d1[:-1] * d1[1:]).sum() / denom
        # 12: autocorr d1 lag 2
        ac2 = (d1[:-2] * d1[2:]).sum() / denom
        # 13: skewness d1
        if sd1 > 1e-8:
            sk = ((d1 - d1.mean()) ** 3).mean() / (sd1 ** 3)
        else:
            sk = 0.0
        # 14: kurtosis d1 (excess)
        if sd1 > 1e-8:
            kr = ((d1 - d1.mean()) ** 4).mean() / (sd1 ** 4) - 3.0
        else:
            kr = 0.0
        f[i] = [mu, sd, rng, mad1, sd1, mxd1, mad2, sd2, mxd2, zc, ac1, ac2, sk, kr]
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    F = compute_features(X)
    # z-score features on train
    feat_mu = F.mean(axis=0)
    feat_sd = F.std(axis=0)
    feat_sd[feat_sd == 0] = 1.0
    Z = ((F - feat_mu) / feat_sd).astype(np.float32)
    n, k = Z.shape
    assert k == N_FEAT

    rng = np.random.default_rng(SEED)
    # MLP: k -> H (ReLU) -> C
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)  # (B, C)
            # backward
            gh = g @ W2.T  # (B, H)
            gh[a <= 0] = 0.0
            grads = [
                z.T @ gh + L2 * W1,   # W1
                gh.sum(0),             # b1
                h.T @ g + L2 * W2,     # W2
                g.sum(0),              # b2
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # magic 0x54535431 ("TS1T" little-endian), d, n_feat, H, C
    magic = 0x54535431
    out = struct.pack("<5i", magic, X.shape[1], N_FEAT, H, C)
    out += feat_mu.astype("<f4").tobytes()
    out += feat_sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-tstat inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (uint8). Output record: 1 byte (class 0/1).
 * Weights format: magic(0x54535431), d, n_feat, H, C (int32 each);
 *   feat_mean[n_feat], feat_std[n_feat] (float32);
 *   W1[n_feat*H], b1[H], W2[H*C], b2[C] (float32, row-major). */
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
    if (nw < 20 || hd[0] != 0x54535431) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], n_feat = hd[2], H = hd[3], C = hd[4];
    if (d != 64 || n_feat != 14 || C != 2 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 20 + 4L * (2L * n_feat + (long)n_feat * H + H + (long)H * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 5);
    const float *feat_std  = feat_mean + n_feat;
    const float *W1 = feat_std + n_feat;
    const float *b1 = W1 + (long)n_feat * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * n_feat);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // 1: mean
        float sum = 0.0f, sum2 = 0.0f;
        float xmin = xf[0], xmax = xf[0];
        for (int j = 0; j < 64; j++) {
            float v = xf[j];
            sum += v; sum2 += v*v;
            if (v < xmin) xmin = v; if (v > xmax) xmax = v;
        }
        float mu = sum / 64.0f;
        float sd = sqrtf(sum2 / 64.0f - mu*mu);
        float rng = xmax - xmin;

        // diff1 (63)
        float d1[63];
        for (int j = 0; j < 63; j++) d1[j] = xf[j+1] - xf[j];
        // 4: mean |d1|, 5: std d1, 6: max |d1|
        float mad1 = 0.0f, sd1_sum = 0.0f, sd1_sum2 = 0.0f, mxd1 = 0.0f;
        for (int j = 0; j < 63; j++) {
            float ad = fabsf(d1[j]);
            mad1 += ad;
            sd1_sum += d1[j];
            sd1_sum2 += d1[j]*d1[j];
            if (ad > mxd1) mxd1 = ad;
        }
        mad1 /= 63.0f;
        float d1_mu = sd1_sum / 63.0f;
        float sd1 = sqrtf(sd1_sum2 / 63.0f - d1_mu*d1_mu);

        // diff2 (62)
        float d2[62];
        for (int j = 0; j < 62; j++) d2[j] = d1[j+1] - d1[j];
        // 7: mean |d2|, 8: std d2, 9: max |d2|
        float mad2 = 0.0f, sd2_sum = 0.0f, sd2_sum2 = 0.0f, mxd2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            float ad = fabsf(d2[j]);
            mad2 += ad;
            sd2_sum += d2[j];
            sd2_sum2 += d2[j]*d2[j];
            if (ad > mxd2) mxd2 = ad;
        }
        mad2 /= 62.0f;
        float d2_mu = sd2_sum / 62.0f;
        float sd2 = sqrtf(sd2_sum2 / 62.0f - d2_mu*d2_mu);

        // 10: zero crossings of d1
        int zc = 0;
        for (int j = 0; j < 62; j++) if (d1[j] * d1[j+1] < 0.0f) zc++;

        // 11: autocorr d1 lag1, 12: lag2
        float denom = 0.0f;
        for (int j = 0; j < 63; j++) denom += d1[j]*d1[j];
        denom += 1e-8f;
        float ac1 = 0.0f, ac2 = 0.0f;
        for (int j = 0; j < 62; j++) ac1 += d1[j]*d1[j+1];
        for (int j = 0; j < 61; j++) ac2 += d1[j]*d1[j+2];
        ac1 /= denom; ac2 /= denom;

        // 13: skewness d1, 14: kurtosis d1 (excess)
        float sk = 0.0f, kr = 0.0f;
        if (sd1 > 1e-8f) {
            float m3 = 0.0f, m4 = 0.0f;
            for (int j = 0; j < 63; j++) {
                float d = d1[j] - d1_mu;
                float d2v = d*d;
                m3 += d2v * d;
                m4 += d2v * d2v;
            }
            m3 /= 63.0f; m4 /= 63.0f;
            sk = m3 / (sd1*sd1*sd1);
            kr = m4 / (sd1*sd1*sd1*sd1) - 3.0f;
        }

        feat[0] = mu; feat[1] = sd; feat[2] = rng;
        feat[3] = mad1; feat[4] = sd1; feat[5] = mxd1;
        feat[6] = mad2; feat[7] = sd2; feat[8] = mxd2;
        feat[9] = (float)zc; feat[10] = ac1; feat[11] = ac2;
        feat[12] = sk; feat[13] = kr;

        // normalize
        for (int j = 0; j < n_feat; j++) {
            feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        }

        // hidden = ReLU(feat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int j = 0; j < n_feat; j++) acc += feat[j] * W1[(long)j * H + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }

        // logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[(long)h * C + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```