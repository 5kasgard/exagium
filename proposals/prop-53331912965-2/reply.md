```hypothesis
Family: label-stat (statistical features + logistic regression).
Why: The anomalies (spike, level shift, frequency change) produce distinct signatures in translation-invariant statistics (extreme differences, zero-crossings, autocorrelations). A linear model on raw bytes must learn position-specific templates; 16 handcrafted features capture the anomaly types directly and are far cheaper to evaluate.
Failure signal: If dev accuracy does not exceed label-linear by ≥1% absolute, the feature set is insufficient.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 123
LR = 0.05
L2 = 1e-4
EPOCHS = 500
EPS = 1e-8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def compute_features(z):  # z: (64,) float64
    n = len(z)
    diff = z[1:] - z[:-1]           # 63
    diff2 = diff[1:] - diff[:-1]    # 62
    feat = np.empty(16, dtype=np.float64)
    feat[0] = z.mean()
    feat[1] = z.std()
    feat[2] = z.max()
    feat[3] = z.min()
    feat[4] = diff.max()
    feat[5] = diff.min()
    feat[6] = np.abs(diff).max()
    feat[7] = np.abs(diff).mean()
    feat[8] = diff2.max()
    feat[9] = diff2.min()
    feat[10] = np.abs(diff2).max()
    feat[11] = ((diff[:-1] * diff[1:]) < 0).sum()  # zero crossings
    zz = (z * z).sum()
    feat[12] = (z[:-1] * z[1:]).sum() / (zz + EPS) if zz > 0 else 0.0
    feat[13] = (z[:-2] * z[2:]).sum() / (zz + EPS) if zz > 0 else 0.0
    feat[14] = (diff * diff).sum()
    feat[15] = (diff2 * diff2).sum()
    return feat

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64

    rng = np.random.default_rng(SEED)

    # per-byte z-scoring
    byte_mean = X_bytes.mean(axis=0).astype(np.float64)
    byte_std = X_bytes.std(axis=0).astype(np.float64)
    byte_std[byte_std == 0] = 1.0
    Z = (X_bytes.astype(np.float64) - byte_mean) / byte_std

    # feature matrix
    F = np.vstack([compute_features(Z[i]) for i in range(n)])
    feat_mean = F.mean(axis=0)
    feat_std = F.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    F_norm = (F - feat_mean) / feat_std

    # logistic regression
    w = np.zeros(16, dtype=np.float64)
    b = 0.0
    for _ in range(EPOCHS):
        logits = F_norm @ w + b
        probs = 1.0 / (1.0 + np.exp(-logits))
        grad_w = (F_norm.T @ (probs - y)) / n + L2 * w
        grad_b = (probs - y).mean()
        w -= LR * grad_w
        b -= LR * grad_b

    # pack weights.bin
    # magic: 0x53544154 ("STAT"), version=1, d=64, n_features=16
    header = struct.pack("<4I", 0x53544154, 1, d, 16)
    out = header
    out += byte_mean.astype("<f4").tobytes()
    out += byte_std.astype("<f4").tobytes()
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<f", np.float32(b))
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

static void compute_features(const float *z, float *feat) {
    float diff[63], diff2[62];
    float sum = 0.0f, sqsum = 0.0f;
    float maxv = -1e30f, minv = 1e30f;
    for (int i = 0; i < 64; i++) {
        sum += z[i];
        sqsum += z[i]*z[i];
        if (z[i] > maxv) maxv = z[i];
        if (z[i] < minv) minv = z[i];
    }
    feat[0] = sum / 64.0f;
    float var = sqsum/64.0f - feat[0]*feat[0];
    feat[1] = var > 0 ? sqrtf(var) : 0.0f;
    feat[2] = maxv;
    feat[3] = minv;

    float max_diff = -1e30f, min_diff = 1e30f, max_abs_diff = 0.0f, sum_abs_diff = 0.0f;
    for (int i = 0; i < 63; i++) {
        diff[i] = z[i+1] - z[i];
        if (diff[i] > max_diff) max_diff = diff[i];
        if (diff[i] < min_diff) min_diff = diff[i];
        float ad = fabsf(diff[i]);
        if (ad > max_abs_diff) max_abs_diff = ad;
        sum_abs_diff += ad;
    }
    feat[4] = max_diff;
    feat[5] = min_diff;
    feat[6] = max_abs_diff;
    feat[7] = sum_abs_diff / 63.0f;

    float max_diff2 = -1e30f, min_diff2 = 1e30f, max_abs_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        diff2[i] = diff[i+1] - diff[i];
        if (diff2[i] > max_diff2) max_diff2 = diff2[i];
        if (diff2[i] < min_diff2) min_diff2 = diff2[i];
        float ad2 = fabsf(diff2[i]);
        if (ad2 > max_abs_diff2) max_abs_diff2 = ad2;
    }
    feat[8] = max_diff2;
    feat[9] = min_diff2;
    feat[10] = max_abs_diff2;

    int zero_cross = 0;
    for (int i = 0; i < 62; i++) {
        if (diff[i] * diff[i+1] < 0.0f) zero_cross++;
    }
    feat[11] = (float)zero_cross;

    float eps = 1e-8f;
    float ac1 = 0.0f, ac2 = 0.0f;
    if (sqsum > eps) {
        for (int i = 0; i < 63; i++) ac1 += z[i] * z[i+1];
        for (int i = 0; i < 62; i++) ac2 += z[i] * z[i+2];
        feat[12] = ac1 / sqsum;
        feat[13] = ac2 / sqsum;
    } else {
        feat[12] = 0.0f;
        feat[13] = 0.0f;
    }

    float energy_diff = 0.0f, energy_diff2 = 0.0f;
    for (int i = 0; i < 63; i++) energy_diff += diff[i] * diff[i];
    for (int i = 0; i < 62; i++) energy_diff2 += diff2[i] * diff2[i];
    feat[14] = energy_diff;
    feat[15] = energy_diff2;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 16 || hd[0] != 0x53544154) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t version = hd[1], d = hd[2], nfeat = hd[3];
    if (version != 1 || d != 64 || nfeat != 16) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + (64+64+16+16+16+1)*4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *byte_mean = (const float *)(wb + 16);
    const float *byte_std = byte_mean + 64;
    const float *feat_mean = byte_std + 64;
    const float *feat_std = feat_mean + 16;
    const float *w = feat_std + 16;
    const float *b = w + 16;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[64], feat[16], fnorm[16];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) {
            z[j] = (xi[j] - byte_mean[j]) / byte_std[j];
        }
        compute_features(z, feat);
        for (int f = 0; f < 16; f++) {
            fnorm[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        }
        float score = b[0];
        for (int f = 0; f < 16; f++) score += w[f] * fnorm[f];
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```