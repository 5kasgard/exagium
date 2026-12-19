```hypothesis
Family: label-temporal-stats. Anomalies (spikes, level shifts, frequency changes) alter temporal statistics (differences, moments, zero-crossings) more distinctly than independent byte distributions. Eight hand-crafted statistics + logistic regression captures this with ~150 bytes weights and ~200 ops/item, far lighter than per-byte linear. Failure: dev accuracy ≤ label-linear or instructions/item > 2× label-linear.
```

```python
"""label-temporal-stats: 8 temporal statistics + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54454D31  # 'TEM1'
NFEAT, NCLASSES = 8, 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, NFEAT), np.float64)
    x = X.astype(np.float64)
    # 0: mean
    f[:, 0] = x.mean(axis=1)
    # 1: std
    f[:, 1] = x.std(axis=1)
    # 2: max abs first diff
    d1 = np.diff(x, axis=1)
    f[:, 2] = np.abs(d1).max(axis=1)
    # 3: mean abs first diff
    f[:, 3] = np.abs(d1).mean(axis=1)
    # 4: max abs second diff
    d2 = np.diff(d1, axis=1)
    f[:, 4] = np.abs(d2).max(axis=1)
    # 5: zero-crossing rate of first diff (sign changes / 62)
    sgn = np.sign(d1)
    zc = ((sgn[:, :-1] * sgn[:, 1:]) < 0).sum(axis=1)
    f[:, 5] = zc / 62.0
    # 6: autocorrelation lag 1
    xm = x - x.mean(axis=1, keepdims=True)
    num = (xm[:, :-1] * xm[:, 1:]).sum(axis=1)
    den = (xm * xm).sum(axis=1) + 1e-12
    f[:, 6] = num / den
    # 7: range (max - min)
    f[:, 7] = x.max(axis=1) - x.min(axis=1)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    F = extract_features(X)  # (n, 8)
    rng = np.random.default_rng(SEED)

    # z-score features
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = ((F - f_mean) / f_std).astype(np.float32)

    n, k = Z.shape
    W = (rng.uniform(-1, 1, (k, NCLASSES)) * np.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(NCLASSES, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, int(np.ceil(SAMPLES / n)))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights: magic, nfeat, nclasses, f_mean[8], f_std[8], W[8*2], b[2]
    out = struct.pack("<3i", MAGIC, NFEAT, NCLASSES)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-temporal-stats infer: ./infer weights.bin in.rec N
 * 8 temporal features + logistic regression. C11, libc, libm only. */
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
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x54454D31 || hdr[1] != 8 || hdr[2] != 2) { fprintf(stderr, "bad weights header\n"); return 3; }
    if (nw != 12 + 8*4 + 8*4 + 16*4 + 2*4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *f_mean = (const float *)(hdr + 3);
    const float *f_std  = f_mean + 8;
    const float *W      = f_std + 8;
    const float *b      = W + 16;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* compute 8 features in one pass */
        double sum = 0, sum2 = 0;
        double maxv = xi[0], minv = xi[0];
        for (int j = 0; j < 64; j++) {
            double v = xi[j];
            sum += v; sum2 += v*v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        double mean = sum / 64.0;
        double variance = sum2 / 64.0 - mean*mean;
        double std = variance > 0 ? sqrt(variance) : 1.0;
        double range = maxv - minv;

        double d1_prev = xi[1] - xi[0];
        double max_abs_d1 = fabs(d1_prev);
        double sum_abs_d1 = fabs(d1_prev);
        double max_abs_d2 = 0;
        int zc = 0;
        double ac_num = 0, ac_den = 0;

        for (int j = 1; j < 63; j++) {
            double d1 = xi[j+1] - xi[j];
            double ad1 = fabs(d1);
            if (ad1 > max_abs_d1) max_abs_d1 = ad1;
            sum_abs_d1 += ad1;

            double d2 = d1 - d1_prev;
            double ad2 = fabs(d2);
            if (ad2 > max_abs_d2) max_abs_d2 = ad2;

            if (d1_prev * d1 < 0) zc++;

            double xm_prev = xi[j] - mean;
            double xm_curr = xi[j+1] - mean;
            ac_num += xm_prev * xm_curr;
            ac_den += xm_prev * xm_prev;
            d1_prev = d1;
        }
        ac_den += (xi[63] - mean) * (xi[63] - mean);
        double zcr = zc / 62.0;
        double ac1 = (ac_den > 0) ? ac_num / ac_den : 0;

        double feat[8] = {mean, std, max_abs_d1, sum_abs_d1/63.0, max_abs_d2, zcr, ac1, range};

        /* z-score and linear */
        float logits[2] = {b[0], b[1]};
        for (int f = 0; f < 8; f++) {
            float z = (float)((feat[f] - f_mean[f]) / f_std[f]);
            logits[0] += z * W[f*2 + 0];
            logits[1] += z * W[f*2 + 1];
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```