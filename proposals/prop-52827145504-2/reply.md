```hypothesis
The anomaly windows exhibit distinct statistical signatures: spikes create large first/second differences and outliers, level shifts change mean/variance, and frequency changes alter the difference energy. A logistic regression on 15 handcrafted features (mean, std, min, max, median, quartiles, first/second difference statistics, outlier counts, and difference energies) captures these signatures with minimal computation. This model should exceed label-linear's accuracy (0.9695) while being far cheaper due to tiny feature size (15 floats) and a single dot product at inference. Failure would be dev accuracy ≤ 0.9695 or inference cost not substantially lower than label-linear.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
MAGIC = b'ANOF'
VERSION = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    feats = np.zeros((n, 15), dtype=np.float32)
    for i in range(n):
        x = X[i].astype(np.float32)
        # 0: mean
        mean = x.mean()
        feats[i,0] = mean
        # 1: std
        std = x.std()
        feats[i,1] = std
        # 2: min
        feats[i,2] = x.min()
        # 3: max
        feats[i,3] = x.max()
        # 4: median, 5: q1, 6: q3
        xs = np.sort(x)
        feats[i,4] = (xs[31] + xs[32]) * 0.5
        feats[i,5] = (xs[15] + xs[16]) * 0.5
        feats[i,6] = (xs[47] + xs[48]) * 0.5
        # first differences
        d1 = x[1:] - x[:-1]
        ad1 = np.abs(d1)
        feats[i,7] = ad1.mean()          # mean abs diff1
        feats[i,8] = ad1.max()           # max abs diff1
        feats[i,13] = (d1*d1).mean()     # energy diff1
        # second differences
        d2 = x[2:] - 2*x[1:-1] + x[:-2]
        ad2 = np.abs(d2)
        feats[i,9] = ad2.mean()          # mean abs diff2
        feats[i,10] = ad2.max()          # max abs diff2
        feats[i,14] = (d2*d2).mean()     # energy diff2
        # outliers
        feats[i,11] = np.sum(x > mean + 3*std)
        feats[i,12] = np.sum(x < mean - 3*std)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    assert card["classes"] == 2
    n = X_bytes.shape[0]

    # Feature extraction
    Z = extract_features(X_bytes)  # (n, 15)
    # Standardize
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd

    # Binary logistic regression weights
    F = Z.shape[1]
    rng = np.random.default_rng(SEED)
    w = (rng.uniform(-1, 1, F) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.float32(0.0)
    params = [w, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            # sigmoid
            logits = z @ w + b
            p = 1.0 / (1.0 + np.exp(-logits))
            # gradient of binary cross-entropy
            g = (p - yy).astype(np.float32)  # (batch,)
            grad_w = (z.T @ g) / len(yy) + L2 * w
            grad_b = g.mean()
            grads = [grad_w, np.float32(grad_b)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Format: magic(4), version(4), F(4), mu[F](f4), sd[F](f4), w[F](f4), b(f4)
    out = bytearray()
    out += MAGIC
    out += struct.pack("<ii", VERSION, F)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<f", b)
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

static int cmp_uint8(const void *a, const void *b) {
    return (*(const uint8_t*)a) - (*(const uint8_t*)b);
}

static void compute_features(const uint8_t *x, float *feat) {
    float sum = 0.0f, sum2 = 0.0f;
    uint8_t sorted[64];
    memcpy(sorted, x, 64);
    qsort(sorted, 64, 1, cmp_uint8);
    for (int i=0;i<64;i++) {
        float v = x[i];
        sum += v;
        sum2 += v*v;
    }
    float mean = sum / 64.0f;
    float variance = sum2/64.0f - mean*mean;
    float std = sqrtf(variance > 0 ? variance : 0.0f);

    feat[0] = mean;
    feat[1] = std;
    feat[2] = sorted[0];
    feat[3] = sorted[63];
    feat[4] = (sorted[31] + sorted[32]) * 0.5f;
    feat[5] = (sorted[15] + sorted[16]) * 0.5f;
    feat[6] = (sorted[47] + sorted[48]) * 0.5f;

    float mean_abs_d1 = 0.0f, max_abs_d1 = 0.0f, energy_d1 = 0.0f;
    float mean_abs_d2 = 0.0f, max_abs_d2 = 0.0f, energy_d2 = 0.0f;
    for (int i=0;i<63;i++) {
        float d = x[i+1] - x[i];
        float ad = fabsf(d);
        mean_abs_d1 += ad;
        if (ad > max_abs_d1) max_abs_d1 = ad;
        energy_d1 += d*d;
    }
    mean_abs_d1 /= 63.0f;
    energy_d1 /= 63.0f;
    for (int i=0;i<62;i++) {
        float d = x[i+2] - 2.0f*x[i+1] + x[i];
        float ad = fabsf(d);
        mean_abs_d2 += ad;
        if (ad > max_abs_d2) max_abs_d2 = ad;
        energy_d2 += d*d;
    }
    mean_abs_d2 /= 62.0f;
    energy_d2 /= 62.0f;

    int outliers_high = 0, outliers_low = 0;
    float thr_high = mean + 3.0f*std;
    float thr_low = mean - 3.0f*std;
    for (int i=0;i<64;i++) {
        if (x[i] > thr_high) outliers_high++;
        if (x[i] < thr_low) outliers_low++;
    }

    feat[7] = mean_abs_d1;
    feat[8] = max_abs_d1;
    feat[9] = mean_abs_d2;
    feat[10] = max_abs_d2;
    feat[11] = (float)outliers_high;
    feat[12] = (float)outliers_low;
    feat[13] = energy_d1;
    feat[14] = energy_d2;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "ANOF", 4) != 0) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t version = *(int32_t*)(wb+4);
    int32_t F = *(int32_t*)(wb+8);
    if (version != 1 || F != 15) { fprintf(stderr, "bad weights version or feature count\n"); return 3; }
    size_t expected = 12 + (size_t)F * 12 + 4; // magic4+ver4+F4 + mu[F]*4 + sd[F]*4 + w[F]*4 + b*4
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float*)(wb + 12);
    const float *sd = mu + F;
    const float *w = sd + F;
    const float *b = w + F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[15];
    float standardized[15];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j=0;j<F;j++) standardized[j] = (feat[j] - mu[j]) / sd[j];
        float score = b[0];
        for (int j=0;j<F;j++) score += standardized[j] * w[j];
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```