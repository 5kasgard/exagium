```hypothesis
Family: label-featmlp (feature-engineered MLP). Compute 16 temporal/statistical features per 64-byte window (mean, variance, min, max, first/second difference stats, autocorrelations, energy ratio, zero-crossings, peak count), standardize, then a 16→32 ReLU→2 MLP. This captures the temporal structure of spikes, level shifts, and frequency changes that per-byte linear models miss. If dev accuracy does not exceed label-linear, the features are insufficient or the anomalies are already linearly separable in byte space.
```
```python
"""label-featmlp: feature-engineered MLP for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Features (16): mean, var, min, max, mean_diff1, var_diff1, max_diff1, min_diff1,
mean_abs_diff1, mean_diff2, var_diff2, autocorr1, autocorr2, energy_ratio,
zero_crossings_diff1, peak_count_diff1.
MLP: 16 -> 32 ReLU -> 2. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic 0x464D5046, d=64, K=16, H=32, C=2; float32 feature_mean[K], feature_std[K],
W1[K*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
K = 16
H = 32
C = 2
MAGIC = 0x464D5046  # 'FMPF'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, K), dtype=np.float32)
    x = X.astype(np.float32)  # 0..255
    for i in range(n):
        xi = x[i]
        # basic stats
        mean = xi.mean()
        var = xi.var()
        f[i, 0] = mean
        f[i, 1] = var
        f[i, 2] = xi.min()
        f[i, 3] = xi.max()
        # first differences
        diff1 = xi[1:] - xi[:-1]  # 63
        mean_diff1 = diff1.mean()
        var_diff1 = diff1.var()
        max_diff1 = diff1.max()
        min_diff1 = diff1.min()
        mean_abs_diff1 = np.abs(diff1).mean()
        f[i, 4] = mean_diff1
        f[i, 5] = var_diff1
        f[i, 6] = max_diff1
        f[i, 7] = min_diff1
        f[i, 8] = mean_abs_diff1
        # second differences
        diff2 = xi[2:] - 2*xi[1:-1] + xi[:-2]  # 62
        f[i, 9] = diff2.mean()
        f[i, 10] = diff2.var()
        # autocorrelations
        xx = xi * xi
        sum_xx = xx.sum()
        if sum_xx > 1e-6:
            ac1 = (xi[:-1] * xi[1:]).sum() / sum_xx
            ac2 = (xi[:-2] * xi[2:]).sum() / sum_xx
        else:
            ac1 = ac2 = 1.0
        f[i, 11] = ac1
        f[i, 12] = ac2
        # energy ratio
        if sum_xx > 1e-6:
            f[i, 13] = (diff1 * diff1).sum() / sum_xx
        else:
            f[i, 13] = 0.0
        # zero crossings of diff1
        zc = ((diff1[:-1] * diff1[1:]) < 0).sum()
        f[i, 14] = float(zc)
        # peak count in diff1 (local maxima)
        peaks = ((diff1[1:-1] > diff1[:-2]) & (diff1[1:-1] > diff1[2:])).sum()
        f[i, 15] = float(peaks)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    assert X.shape[1] == 64 and card["classes"] == 2

    F = compute_features(X)  # (n, K)
    # standardize features
    f_mean = F.mean(axis=0).astype(np.float32)
    f_std = F.std(axis=0).astype(np.float32)
    f_std[f_std < 1e-6] = 1.0
    Z = ((F - f_mean) / f_std).astype(np.float32)

    n, k = Z.shape
    assert k == K
    rng = np.random.default_rng(SEED)
    # MLP init
    W1 = (rng.uniform(-1, 1, (K, H)) * math.sqrt(6.0 / K)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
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
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a1 = z @ W1 + b1
            h = np.maximum(a1, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            # backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = g @ W2.T
            gh[a1 <= 0] = 0.0
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<5i", MAGIC, 64, K, H, C)
    out += f_mean.tobytes() + f_std.tobytes()
    out += W1.tobytes() + b1.tobytes() + W2.tobytes() + b2.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-featmlp inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format: magic 0x464D5046, d=64, K=16, H=32, C=2;
 * float32 feature_mean[K], feature_std[K], W1[K*H], b1[H], W2[H*C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x464D5046) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], H = hd[3], C = hd[4];
    if (d != 64 || K != 16 || H != 32 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * (2L*K + (long)K*H + H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *f_mean = (const float *)(hd + 5);
    const float *f_std = f_mean + K;
    const float *W1 = f_std + K;
    const float *b1 = W1 + (long)K * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16];
    float hidden[32];
    float logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute features
        float sum = 0.0f, sum_sq = 0.0f;
        float minv = 255.0f, maxv = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            sum += v;
            sum_sq += v * v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean = sum / 64.0f;
        float var = sum_sq / 64.0f - mean * mean;
        feat[0] = mean; feat[1] = var; feat[2] = minv; feat[3] = maxv;

        // first differences
        float diff1[63];
        float sum_d1 = 0.0f, sum_d1_sq = 0.0f;
        float max_d1 = -1e9f, min_d1 = 1e9f, sum_abs_d1 = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = (float)xi[j+1] - (float)xi[j];
            diff1[j] = d;
            sum_d1 += d;
            sum_d1_sq += d * d;
            if (d > max_d1) max_d1 = d;
            if (d < min_d1) min_d1 = d;
            sum_abs_d1 += fabsf(d);
        }
        float mean_d1 = sum_d1 / 63.0f;
        float var_d1 = sum_d1_sq / 63.0f - mean_d1 * mean_d1;
        feat[4] = mean_d1; feat[5] = var_d1; feat[6] = max_d1; feat[7] = min_d1; feat[8] = sum_abs_d1 / 63.0f;

        // second differences
        float sum_d2 = 0.0f, sum_d2_sq = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d = (float)xi[j+2] - 2.0f*(float)xi[j+1] + (float)xi[j];
            sum_d2 += d;
            sum_d2_sq += d * d;
        }
        float mean_d2 = sum_d2 / 62.0f;
        float var_d2 = sum_d2_sq / 62.0f - mean_d2 * mean_d2;
        feat[9] = mean_d2; feat[10] = var_d2;

        // autocorrelations
        float ac1 = 0.0f, ac2 = 0.0f;
        if (sum_sq > 1e-6f) {
            for (int j = 0; j < 63; j++) ac1 += (float)xi[j] * (float)xi[j+1];
            for (int j = 0; j < 62; j++) ac2 += (float)xi[j] * (float)xi[j+2];
            ac1 /= sum_sq; ac2 /= sum_sq;
        } else {
            ac1 = ac2 = 1.0f;
        }
        feat[11] = ac1; feat[12] = ac2;

        // energy ratio
        if (sum_sq > 1e-6f) feat[13] = sum_d1_sq / sum_sq;
        else feat[13] = 0.0f;

        // zero crossings of diff1
        int zc = 0;
        for (int j = 0; j < 62; j++) if (diff1[j] * diff1[j+1] < 0.0f) zc++;
        feat[14] = (float)zc;

        // peak count in diff1
        int peaks = 0;
        for (int j = 1; j < 62; j++) if (diff1[j] > diff1[j-1] && diff1[j] > diff1[j+1]) peaks++;
        feat[15] = (float)peaks;

        // standardize
        for (int j = 0; j < K; j++) {
            feat[j] = (feat[j] - f_mean[j]) / f_std[j];
        }

        // MLP forward: 16 -> 32 ReLU -> 2
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int j = 0; j < K; j++) acc += feat[j] * W1[(long)j * H + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[(long)h * C + c];
            logits[c] = acc;
        }
        // argmax
        out_byte = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```