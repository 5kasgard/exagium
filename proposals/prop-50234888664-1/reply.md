```hypothesis
Family: label-stat-linear. A linear model on 10 hand-crafted statistical features (mean, std, min, max, range, mean/max 1st/2nd differences, lag-1 autocorrelation, zero-crossing rate) extracted from each 64-sample window. These features directly target the three anomaly types: spikes inflate max 1st/2nd diff, level shifts change mean/std, frequency changes alter autocorrelation and zero-crossings. The model is tiny (10 features × 2 classes) and inference is a few hundred FLOPs. If dev accuracy does not exceed label-linear, the anomalies are not well summarized by these global statistics.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
L2_CANDIDATES = [1e-3, 1e-4, 1e-5]  # tuned on last 20% of train.in

MAGIC = 0x46454154  # "FEAT"
N_FEAT = 10
N_CLASS = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8 -> (n, 10) float32
    x = X.astype(np.float32)
    n = x.shape[0]
    f = np.empty((n, N_FEAT), np.float32)
    # 0: mean
    f[:, 0] = x.mean(axis=1)
    # 1: std
    f[:, 1] = x.std(axis=1)
    # 2: min
    f[:, 2] = x.min(axis=1)
    # 3: max
    f[:, 3] = x.max(axis=1)
    # 4: range
    f[:, 4] = f[:, 3] - f[:, 2]
    # 1st differences
    d1 = np.diff(x, axis=1)
    ad1 = np.abs(d1)
    f[:, 5] = ad1.mean(axis=1)
    f[:, 6] = ad1.max(axis=1)
    # 2nd differences
    d2 = np.diff(d1, axis=1)
    ad2 = np.abs(d2)
    f[:, 7] = ad2.mean(axis=1)
    f[:, 8] = ad2.max(axis=1)
    # lag-1 autocorrelation
    xm = x - f[:, 0:1]
    num = (xm[:, :-1] * xm[:, 1:]).sum(axis=1)
    den = (xm * xm).sum(axis=1)
    f[:, 9] = np.where(den > 0, num / den, 0.0)
    return f


def train_logreg(Z, y, l2, rng, epochs):
    n, d = Z.shape
    W = np.zeros((d, N_CLASS), np.float32)
    b = np.zeros(N_CLASS, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_W = (z.T @ probs) / len(yy) + l2 * W
            grad_b = probs.mean(axis=0)
            t += 1
            for param, grad, m, v in [(W, grad_W, mW, vW), (b, grad_b, mb, vb)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # split: last 20% for tuning
    split = int(0.8 * n)
    X_tr, X_tune = X[:split], X[split:]
    y_tr, y_tune = y[:split], y[split:]

    F_tr = extract_features(X_tr)
    F_tune = extract_features(X_tune)

    # normalize on training split
    mu = F_tr.mean(axis=0).astype(np.float32)
    sd = F_tr.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z_tr = ((F_tr - mu) / sd).astype(np.float32)
    Z_tune = ((F_tune - mu) / sd).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_tr)))
    best_acc, best_l2, best_W, best_b = -1, None, None, None
    for l2 in L2_CANDIDATES:
        W, b = train_logreg(Z_tr, y_tr, l2, rng, epochs)
        logits = Z_tune @ W + b
        pred = logits.argmax(axis=1)
        acc = (pred == y_tune).mean()
        if acc > best_acc:
            best_acc, best_l2, best_W, best_b = acc, l2, W.copy(), b.copy()

    # retrain on all data with best_l2
    F_all = extract_features(X)
    Z_all = ((F_all - mu) / sd).astype(np.float32)
    epochs_all = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W_final, b_final = train_logreg(Z_all, y, best_l2, rng, epochs_all)

    # pack weights: magic, n_feat, n_class, mu[10], sd[10], W[10*2], b[2]
    out = struct.pack("<3i", MAGIC, N_FEAT, N_CLASS)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += best_W.astype("<f4").tobytes()
    out += best_b.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != 10 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * (d + d + d * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *mu = (const float *)(hd + 3);
    const float *sd = mu + d;
    const float *W = sd + d;
    const float *b = W + d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], z[10], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute features
        float sum = 0, sum2 = 0;
        float mn = 255, mx = 0;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v;
            sum2 += v * v;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        float mean = sum / 64.0f;
        float std = sqrtf(sum2 / 64.0f - mean * mean);
        feat[0] = mean;
        feat[1] = std;
        feat[2] = mn;
        feat[3] = mx;
        feat[4] = mx - mn;

        float d1_sum = 0, d1_max = 0;
        float prev = xi[0];
        for (int j = 1; j < 64; j++) {
            float cur = xi[j];
            float diff = fabsf(cur - prev);
            d1_sum += diff;
            if (diff > d1_max) d1_max = diff;
            prev = cur;
        }
        feat[5] = d1_sum / 63.0f;
        feat[6] = d1_max;

        float d2_sum = 0, d2_max = 0;
        float prev2 = xi[0], prev1 = xi[1];
        for (int j = 2; j < 64; j++) {
            float cur = xi[j];
            float diff = fabsf(cur - 2.0f * prev1 + prev2);
            d2_sum += diff;
            if (diff > d2_max) d2_max = diff;
            prev2 = prev1; prev1 = cur;
        }
        feat[7] = d2_sum / 62.0f;
        feat[8] = d2_max;

        // lag-1 autocorrelation
        float num = 0, den = 0;
        for (int j = 0; j < 63; j++) {
            float a = xi[j] - mean;
            float b = xi[j + 1] - mean;
            num += a * b;
            den += a * a;
        }
        feat[9] = (den > 0) ? num / den : 0.0f;

        // normalize and classify
        for (int j = 0; j < 10; j++) z[j] = (feat[j] - mu[j]) / sd[j];
        score[0] = b[0]; score[1] = b[1];
        for (int j = 0; j < 10; j++) {
            score[0] += z[j] * W[j * 2 + 0];
            score[1] += z[j] * W[j * 2 + 1];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```