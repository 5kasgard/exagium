```hypothesis
Family: label-anomaly-feat (linear classifier on 10 hand-crafted features).
Why: The three anomaly types (spike, level shift, frequency change) produce distinct signatures in summary statistics (mean, std, half-window means, lag-1 autocorrelation, extreme-value counts). A linear model on these 10 features should detect anomalies with far fewer parameters and lower compute than the per-byte linear baseline.
Failure: If dev accuracy does not exceed label-linear, the features are insufficient (e.g., frequency change needs higher-lag autocorrelation) or the linear decision boundary is too simple.
```

```python
"""label-anomaly-feat: linear classifier on 10 hand-crafted features for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (float32): mean, std, max, min, range, mean_first32, mean_last32, diff_halves, acf1, spike_high, spike_low.
Normalized per feature on training set. Logistic regression with Adam (same hyperparams as label-linear).
Weights format: magic 0x414E4F4D, int32 F, H, C; float32 mean[F], std[F]; float32 W1[F*C], b1[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
H = 0  # linear


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(buf):
    """buf: 64 bytes -> 11 float32 features."""
    x = (np.frombuffer(buf, dtype=np.uint8).astype(np.float32) / 255.0) * 8.0 - 4.0
    mu = x.mean()
    sd = x.std()
    if sd == 0:
        sd = 1.0
    xm = x - mu
    # basic stats
    f0 = mu
    f1 = sd
    f2 = x.max()
    f3 = x.min()
    f4 = f2 - f3
    # half-window means
    f5 = x[:32].mean()
    f6 = x[32:].mean()
    f7 = f5 - f6
    # lag-1 autocorrelation
    ac_num = np.dot(xm[:-1], xm[1:])
    ac_den = np.dot(xm, xm)
    f8 = ac_num / ac_den if ac_den > 0 else 0.0
    # spike counts (beyond 3 sigma)
    th_hi = mu + 3 * sd
    th_lo = mu - 3 * sd
    f9 = float(np.sum(x > th_hi))
    f10 = float(np.sum(x < th_lo))
    return np.array([f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10], dtype=np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    C = card["classes"]
    assert C == 2

    # load data
    train_bufs = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(train_bufs)
    F = 11

    # compute features
    X = np.zeros((n, F), dtype=np.float32)
    for i, buf in enumerate(train_bufs):
        X[i] = compute_features(buf)

    # normalize per feature
    feat_mean = X.mean(axis=0)
    feat_std = X.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = ((X - feat_mean) / feat_std).astype(np.float32)

    # train logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W1 + b1
            g = softmax_grad(logits, yy)
            grad_W1 = z.T @ g + L2 * W1
            grad_b1 = g.sum(0)
            grads = [grad_W1, grad_b1]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights
    magic = 0x414E4F4D  # "ANOM"
    out = struct.pack("<4i", magic, F, H, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anomaly-feat inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic 0x414E4F4D, int32 F, H, C; float32 mean[F], std[F]; float32 W1[F*C], b1[C]. */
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

static void compute_features(const unsigned char *buf, float *feat) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (buf[i] / 255.0f) * 8.0f - 4.0f;

    float sum = 0.0f, sum_sq = 0.0f;
    float maxv = x[0], minv = x[0];
    for (int i = 0; i < 64; i++) {
        sum += x[i];
        if (x[i] > maxv) maxv = x[i];
        if (x[i] < minv) minv = x[i];
    }
    float mean = sum / 64.0f;
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        sum_sq += d * d;
    }
    float std = sqrtf(sum_sq / 64.0f);
    if (std == 0.0f) std = 1.0f;

    float sum_first = 0.0f, sum_second = 0.0f;
    for (int i = 0; i < 32; i++) sum_first += x[i];
    for (int i = 32; i < 64; i++) sum_second += x[i];
    float mean_first = sum_first / 32.0f;
    float mean_second = sum_second / 32.0f;

    float ac_num = 0.0f, ac_den = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d1 = x[i] - mean;
        float d2 = x[i+1] - mean;
        ac_num += d1 * d2;
        ac_den += d1 * d1;
    }
    float acf1 = (ac_den > 0.0f) ? ac_num / ac_den : 0.0f;

    float th_hi = mean + 3.0f * std;
    float th_lo = mean - 3.0f * std;
    int spike_high = 0, spike_low = 0;
    for (int i = 0; i < 64; i++) {
        if (x[i] > th_hi) spike_high++;
        if (x[i] < th_lo) spike_low++;
    }

    feat[0] = mean;
    feat[1] = std;
    feat[2] = maxv;
    feat[3] = minv;
    feat[4] = maxv - minv;
    feat[5] = mean_first;
    feat[6] = mean_second;
    feat[7] = mean_first - mean_second;
    feat[8] = acf1;
    feat[9] = (float)spike_high;
    feat[10] = (float)spike_low;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 11 || H != 0 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 16L + 8L * F + 4L * (F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std = feat_mean + F;
    const float *W1 = feat_std + F;
    const float *b1 = W1 + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[11], znorm[11], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        compute_features(xi, feat);
        for (int j = 0; j < F; j++) znorm[j] = (feat[j] - feat_mean[j]) / feat_std[j];

        for (int c = 0; c < C; c++) {
            float acc = b1[c];
            for (int j = 0; j < F; j++) acc += znorm[j] * W1[j * C + c];
            logits[c] = acc;
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```