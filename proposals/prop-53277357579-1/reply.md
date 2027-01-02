```hypothesis
Family: anommlp - 16 hand-crafted time-series features + 2-layer MLP (32 ReLU hidden).
Why: Anomalies are spike (high 2nd diff), level shift (cusum), freq change (autocorr/zero-cross); features target each explicitly; MLP learns interactions; far fewer ops than CNN.
Failure: Dev accuracy ≤ 0.9695 (linear baseline) means features insufficient or MLP overfits.
```
```python
"""anommlp: 16 statistical features + 2-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Exports feature stats and MLP weights as float32."""
import json, math, struct, sys

import numpy as np

HIDDEN = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # 'ANOM'
NFEAT = 16
NCLASSES = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def bytes_to_float(arr):
    # quantized as (x+4)/8*255 rounded clipped -> x = byte/255*8 - 4
    return (arr.astype(np.float32) * (8.0 / 255.0) - 4.0)


def compute_features(X_bytes):
    # X_bytes: (n, 64) uint8
    n, d = X_bytes.shape
    assert d == 64
    X = bytes_to_float(X_bytes)  # (n, 64)
    feats = np.zeros((n, NFEAT), np.float32)

    for i in range(n):
        x = X[i]
        mu = x.mean()
        xc = x - mu
        var = (xc * xc).mean()
        std = math.sqrt(var + 1e-8)
        diff1 = x[1:] - x[:-1]          # 63
        diff2 = diff1[1:] - diff1[:-1]  # 62

        # 1 mean
        feats[i, 0] = mu
        # 2 std
        feats[i, 1] = std
        # 3 max
        feats[i, 2] = x.max()
        # 4 min
        feats[i, 3] = x.min()
        # 5 mean |diff1|
        feats[i, 4] = np.abs(diff1).mean()
        # 6 std diff1
        feats[i, 5] = diff1.std()
        # 7 max |diff2| (spike)
        feats[i, 6] = np.abs(diff2).max()
        # 8 zero-crossing rate of diff1
        zc = ((diff1[:-1] * diff1[1:]) < 0).sum()
        feats[i, 7] = zc / 62.0
        # 9 autocorr lag 1
        feats[i, 8] = (xc[:-1] * xc[1:]).sum() / (var * 63 + 1e-8)
        # 10 autocorr lag 2
        feats[i, 9] = (xc[:-2] * xc[2:]).sum() / (var * 62 + 1e-8)
        # 11 cusum max |cumsum(xc)|
        feats[i, 10] = np.abs(xc.cumsum()).max()
        # 12 sum diff2^2 (high-freq energy)
        feats[i, 11] = (diff2 * diff2).sum()
        # 13 mean |diff2|
        feats[i, 12] = np.abs(diff2).mean()
        # 14 skewness
        feats[i, 13] = (xc**3).mean() / (std**3 + 1e-8)
        # 15 kurtosis (excess)
        feats[i, 14] = (xc**4).mean() / (var**2 + 1e-8) - 3.0
        # 16 range
        feats[i, 15] = x.max() - x.min()

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == NCLASSES

    # Compute features
    Z = compute_features(X_bytes)  # (n, 16)
    n, k = Z.shape
    assert k == NFEAT

    # Standardize features on training set
    fmean = Z.mean(axis=0).astype(np.float32)
    fstd = Z.std(axis=0).astype(np.float32)
    fstd[fstd < 1e-6] = 1.0
    Z = ((Z - fmean) / fstd).astype(np.float32)

    rng = np.random.default_rng(SEED)
    # MLP: 16 -> 32 -> 2
    W1 = (rng.uniform(-1, 1, (k, HIDDEN)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            g = softmax_grad(logits, yy)
            gh = (g @ W2.T) * (h > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h_relu.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export: magic, nfeat, hidden, nclasses, fmean[16], fstd[16], W1[16*32], b1[32], W2[32*2], b2[2]
    out = struct.pack("<4i", MAGIC, NFEAT, HIDDEN, NCLASSES)
    out += fmean.tobytes() + fstd.tobytes()
    out += W1.tobytes() + b1.tobytes()
    out += W2.tobytes() + b2.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* anommlp: 16 features + 2-layer MLP (32 ReLU) for anomaly detection.
 * ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0/1). */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int nfeat = hd[1], hidden = hd[2], nclass = hd[3];
    if (nfeat != 16 || hidden != 32 || nclass != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * (16*2 + 16*32 + 32 + 32*2 + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *fmean = (const float *)(hd + 4);
    const float *fstd  = fmean + 16;
    const float *W1    = fstd + 16;
    const float *b1    = W1 + 16*32;
    const float *W2    = b1 + 32;
    const float *b2    = W2 + 32*2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], h[32], logits[2];
    unsigned char best;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert bytes to float: x = byte * (8/255) - 4
        float sum = 0.0f, sum2 = 0.0f, xmax = -1e9f, xmin = 1e9f;
        float xf[64];
        for (int j = 0; j < 64; j++) {
            float v = xi[j] * (8.0f/255.0f) - 4.0f;
            xf[j] = v;
            sum += v;
            if (v > xmax) xmax = v;
            if (v < xmin) xmin = v;
        }
        float mean = sum / 64.0f;
        for (int j = 0; j < 64; j++) {
            float xc = xf[j] - mean;
            sum2 += xc * xc;
        }
        float var = sum2 / 64.0f;
        float std = sqrtf(var + 1e-8f);

        // diff1 (63), diff2 (62)
        float diff1[63], diff2[62];
        float sum_abs_d1 = 0.0f, sum_d1 = 0.0f, sum_d1_sq = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = xf[j+1] - xf[j];
            diff1[j] = d;
            sum_abs_d1 += fabsf(d);
            sum_d1 += d;
            sum_d1_sq += d * d;
        }
        float mean_d1 = sum_d1 / 63.0f;
        float var_d1 = sum_d1_sq / 63.0f - mean_d1 * mean_d1;
        if (var_d1 < 0) var_d1 = 0;
        float std_d1 = sqrtf(var_d1 + 1e-8f);

        float max_abs_d2 = 0.0f, sum_abs_d2 = 0.0f, sum_d2_sq = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d = diff1[j+1] - diff1[j];
            diff2[j] = d;
            float ad = fabsf(d);
            if (ad > max_abs_d2) max_abs_d2 = ad;
            sum_abs_d2 += ad;
            sum_d2_sq += d * d;
        }

        // zero-crossings of diff1
        int zc = 0;
        for (int j = 0; j < 62; j++) if (diff1[j] * diff1[j+1] < 0) zc++;

        // autocorr lag 1, 2
        float ac1 = 0.0f, ac2 = 0.0f, xc[64];
        for (int j = 0; j < 64; j++) xc[j] = xf[j] - mean;
        for (int j = 0; j < 63; j++) ac1 += xc[j] * xc[j+1];
        for (int j = 0; j < 62; j++) ac2 += xc[j] * xc[j+2];
        ac1 /= (var * 63.0f + 1e-8f);
        ac2 /= (var * 62.0f + 1e-8f);

        // cusum max |cumsum(xc)|
        float cusum = 0.0f, cusum_max = 0.0f;
        for (int j = 0; j < 64; j++) {
            cusum += xc[j];
            float ac = fabsf(cusum);
            if (ac > cusum_max) cusum_max = ac;
        }

        // skewness, kurtosis
        float sum3 = 0.0f, sum4 = 0.0f;
        for (int j = 0; j < 64; j++) {
            float xc3 = xc[j] * xc[j] * xc[j];
            sum3 += xc3;
            sum4 += xc3 * xc[j];
        }
        float skew = sum3 / 64.0f / (std*std*std + 1e-8f);
        float kurt = sum4 / 64.0f / (var*var + 1e-8f) - 3.0f;

        // Assemble features
        feat[0] = mean;
        feat[1] = std;
        feat[2] = xmax;
        feat[3] = xmin;
        feat[4] = sum_abs_d1 / 63.0f;
        feat[5] = std_d1;
        feat[6] = max_abs_d2;
        feat[7] = zc / 62.0f;
        feat[8] = ac1;
        feat[9] = ac2;
        feat[10] = cusum_max;
        feat[11] = sum_d2_sq;
        feat[12] = sum_abs_d2 / 62.0f;
        feat[13] = skew;
        feat[14] = kurt;
        feat[15] = xmax - xmin;

        // Standardize
        for (int j = 0; j < 16; j++) feat[j] = (feat[j] - fmean[j]) / fstd[j];

        // MLP forward: 16 -> 32 (ReLU) -> 2
        for (int u = 0; u < 32; u++) {
            float acc = b1[u];
            for (int j = 0; j < 16; j++) acc += feat[j] * W1[j*32 + u];
            h[u] = acc > 0.0f ? acc : 0.0f;
        }
        for (int c = 0; c < 2; c++) {
            float acc = b2[c];
            for (int u = 0; u < 32; u++) acc += h[u] * W2[u*2 + c];
            logits[c] = acc;
        }
        best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```