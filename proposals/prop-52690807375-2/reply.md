```hypothesis
Family: label-anomfeat (tiny MLP on 9 handcrafted temporal features).
Why: Anomalies are spikes, level shifts, and frequency changes in sinusoids; per-byte linear models ignore temporal structure. Nine statistics (mean, std, 1st/2nd difference moments, max abs differences, lag-1 autocorrelation) capture these explicitly. A 9→16→2 MLP adds non-linear interactions (e.g., spike+shift) with only ~300 multiply-adds per item, far cheaper than 64×256 lookup tables.
Fail signal: dev accuracy ≤ label-linear baseline, or instr/item ≥ 2× label-linear.
```

```python
"""label-anomfeat: tiny MLP on 9 handcrafted temporal features for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features (computed on uint8 bytes 0..255):
 0 mean, 1 std, 2 mean diff, 3 std diff, 4 mean diff2, 5 std diff2,
 6 max|diff|, 7 max|diff2|, 8 autocorr lag1.
Normalized (z-score) on training set. MLP: 9 -> 16 ReLU -> 2 softmax.
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic 0x414E4F46 ('FONA'), nfeat=9, H=16, C=2,
         fmean[9], fstd[9], W1[9*16], b1[16], W2[16*2], b2[2] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, 9), dtype=np.float64)
    x = X.astype(np.float64)
    f[:, 0] = x.mean(axis=1)
    f[:, 1] = x.std(axis=1)
    d1 = np.diff(x, axis=1)           # (n, 63)
    f[:, 2] = d1.mean(axis=1)
    f[:, 3] = d1.std(axis=1)
    f[:, 6] = np.abs(d1).max(axis=1)
    d2 = np.diff(d1, axis=1)          # (n, 62)
    f[:, 4] = d2.mean(axis=1)
    f[:, 5] = d2.std(axis=1)
    f[:, 7] = np.abs(d2).max(axis=1)
    # lag-1 autocorrelation
    x0 = x[:, :-1]
    x1 = x[:, 1:]
    num = ((x0 - f[:, 0:1]) * (x1 - f[:, 0:1])).sum(axis=1)
    den = ((x0 - f[:, 0:1])**2).sum(axis=1) + 1e-12
    f[:, 8] = num / den
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    F = compute_features(X)
    fmean = F.mean(axis=0)
    fstd = F.std(axis=0) + 1e-8
    Z = ((F - fmean) / fstd).astype(np.float32)

    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    magic = 0x414E4F46  # 'FONA'
    out = struct.pack("<4i", magic, 9, H, C)
    out += fmean.astype("<f4").tobytes()
    out += fstd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anomfeat infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte class (0 or 1).
 * Weights format (little-endian):
 *   uint32 magic=0x414E4F46, nfeat=9, H=16, C=2
 *   float32 fmean[9], fstd[9]
 *   float32 W1[9*16], b1[16], W2[16*2], b2[2] */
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
    uint8_t *wb = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 16 || hd[0] != 0x414E4F46 || hd[1] != 9 || hd[2] != 16 || hd[3] != 2) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    const float *fmean = (const float *)(hd + 4);
    const float *fstd  = fmean + 9;
    const float *W1    = fstd + 9;
    const float *b1    = W1 + 9 * 16;
    const float *W2    = b1 + 16;
    const float *b2    = W2 + 16 * 2;
    size_t expected = 16 + 4 * (9 + 9 + 9*16 + 16 + 16*2 + 2);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[9], hidden[16], scores[2];
    unsigned char xbuf[64];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        memcpy(xbuf, xi, 64);

        // compute 9 features
        double sum = 0.0, sum2 = 0.0;
        for (int j = 0; j < 64; j++) { double v = xbuf[j]; sum += v; sum2 += v*v; }
        double mean = sum / 64.0;
        double std = sqrt(sum2/64.0 - mean*mean); if (std < 1e-8) std = 1e-8;

        double d1_sum = 0.0, d1_sum2 = 0.0, max_abs_d1 = 0.0;
        for (int j = 0; j < 63; j++) {
            double d = (double)xbuf[j+1] - (double)xbuf[j];
            d1_sum += d; d1_sum2 += d*d;
            double ad = fabs(d); if (ad > max_abs_d1) max_abs_d1 = ad;
        }
        double d1_mean = d1_sum / 63.0;
        double d1_std = sqrt(d1_sum2/63.0 - d1_mean*d1_mean); if (d1_std < 1e-8) d1_std = 1e-8;

        double d2_sum = 0.0, d2_sum2 = 0.0, max_abs_d2 = 0.0;
        for (int j = 0; j < 62; j++) {
            double d = (double)xbuf[j+2] - 2.0*(double)xbuf[j+1] + (double)xbuf[j];
            d2_sum += d; d2_sum2 += d*d;
            double ad = fabs(d); if (ad > max_abs_d2) max_abs_d2 = ad;
        }
        double d2_mean = d2_sum / 62.0;
        double d2_std = sqrt(d2_sum2/62.0 - d2_mean*d2_mean); if (d2_std < 1e-8) d2_std = 1e-8;

        double ac_num = 0.0, ac_den = 0.0;
        for (int j = 0; j < 63; j++) {
            double d0 = (double)xbuf[j] - mean;
            double d1 = (double)xbuf[j+1] - mean;
            ac_num += d0 * d1;
            ac_den += d0 * d0;
        }
        double ac = (ac_den > 1e-12) ? ac_num / ac_den : 0.0;

        feat[0] = (float)mean; feat[1] = (float)std;
        feat[2] = (float)d1_mean; feat[3] = (float)d1_std;
        feat[4] = (float)d2_mean; feat[5] = (float)d2_std;
        feat[6] = (float)max_abs_d1; feat[7] = (float)max_abs_d2;
        feat[8] = (float)ac;

        // normalize
        for (int j = 0; j < 9; j++) feat[j] = (feat[j] - fmean[j]) / fstd[j];

        // hidden layer: ReLU(W1^T feat + b1)
        for (int h = 0; h < 16; h++) {
            float acc = b1[h];
            for (int j = 0; j < 9; j++) acc += feat[j] * W1[j * 16 + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }
        // output layer
        scores[0] = b2[0]; scores[1] = b2[1];
        for (int h = 0; h < 16; h++) {
            float hv = hidden[h];
            scores[0] += hv * W2[h * 2 + 0];
            scores[1] += hv * W2[h * 2 + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```