```hypothesis
Family: label-ar2 (AR(2) residual statistics + logistic regression). Normal windows are noisy sinusoids, which are perfectly modeled by AR(2): x[t] ≈ a1·x[t-1] + a2·x[t-2]. Anomalies (spikes, level shifts, frequency changes) produce large, structured prediction residuals. Five residual statistics (MSE, max|res|, mean|res|, std, lag-1 autocorr) capture these signatures. This strong inductive bias should beat label-linear (which ignores temporal recurrence) on accuracy, with far fewer parameters and faster inference. Failure mode: if quantization noise swamps anomaly residuals or base frequency varies across normal windows.
```
```python
"""AR(2) anomaly detector: fits AR(2) on normal windows, uses residual statistics for logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS = 0.1, 1e-4, 64, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequant(b):
    return (b.astype(np.float32) * (8.0 / 255.0) - 4.0)


def fit_ar2(X_normal):
    x_t = X_normal[:, 2:].reshape(-1)
    x_t1 = X_normal[:, 1:63].reshape(-1)
    x_t2 = X_normal[:, 0:62].reshape(-1)
    A = np.array([
        [np.sum(x_t1 * x_t1), np.sum(x_t1 * x_t2)],
        [np.sum(x_t1 * x_t2), np.sum(x_t2 * x_t2)]
    ], dtype=np.float64)
    b_vec = np.array([
        np.sum(x_t * x_t1),
        np.sum(x_t * x_t2)
    ], dtype=np.float64)
    a1, a2 = np.linalg.solve(A, b_vec)
    return np.float32(a1), np.float32(a2)


def compute_features(X, a1, a2):
    r = X[:, 2:] - a1 * X[:, 1:63] - a2 * X[:, 0:62]
    f1 = np.mean(r * r, axis=1)
    f2 = np.max(np.abs(r), axis=1)
    f3 = np.mean(np.abs(r), axis=1)
    f4 = np.std(r, axis=1)
    r1 = r[:, 1:]
    r0 = r[:, :-1]
    num = np.sum(r1 * r0, axis=1)
    den = np.sum(r0 * r0, axis=1) + 1e-8
    f5 = num / den
    return np.stack([f1, f2, f3, f4, f5], axis=1).astype(np.float32)


def logistic_train(F, y, rng):
    n, d = F.shape
    w = rng.uniform(-0.1, 0.1, d).astype(np.float32)
    b = np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_b, v_b = np.float32(0.0), np.float32(0.0)
    t = 0
    beta1, beta2 = 0.9, 0.999
    for _ in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = F[idx], y[idx]
            logits = Xb @ w + b
            p = 1.0 / (1.0 + np.exp(-logits))
            diff = (p - yb).astype(np.float32)
            grad_w = (Xb.T @ diff) / len(yb) + L2 * w
            grad_b = np.mean(diff)
            t += 1
            m_w = beta1 * m_w + (1 - beta1) * grad_w
            v_w = beta2 * v_w + (1 - beta2) * grad_w * grad_w
            m_b = beta1 * m_b + (1 - beta1) * grad_b
            v_b = beta2 * v_b + (1 - beta2) * grad_b * grad_b
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            m_b_hat = m_b / (1 - beta1 ** t)
            v_b_hat = v_b / (1 - beta2 ** t)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + 1e-8)
            b -= LR * m_b_hat / (np.sqrt(v_b_hat) + 1e-8)
    return w, b


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    assert card["classes"] == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    X = dequant(X_bytes)
    normal_mask = (y == 0)
    X_normal = X[normal_mask]
    a1, a2 = fit_ar2(X_normal)

    F = compute_features(X, a1, a2)
    feat_mean = F.mean(axis=0).astype(np.float32)
    feat_std = F.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    F_norm = (F - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    w, b = logistic_train(F_norm, y, rng)

    magic = 0x41523246  # "AR2F"
    version = 1
    out = struct.pack("<2I", magic, version)
    out += struct.pack("<2f", a1, a2)
    out += feat_mean.tobytes()
    out += feat_std.tobytes()
    out += w.tobytes()
    out += struct.pack("<f", b)

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* AR(2) anomaly detector: ./infer weights.bin in.rec N */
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
    if (nw != 80) { fprintf(stderr, "bad weights size %ld\n", nw); return 3; }

    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x41523246 || hd[1] != 1) { fprintf(stderr, "bad weights magic/version\n"); return 3; }

    float *fp = (float *)(hd + 2);
    float a1 = fp[0], a2 = fp[1];
    float *feat_mean = fp + 2;
    float *feat_std = fp + 7;
    float *w = fp + 12;
    float b = fp[17];

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xf[64];
    float r[62];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        for (int j = 0; j < 64; j++) {
            xf[j] = xi[j] * (8.0f / 255.0f) - 4.0f;
        }

        for (int t = 2; t < 64; t++) {
            r[t-2] = xf[t] - a1 * xf[t-1] - a2 * xf[t-2];
        }

        float f1 = 0.0f, f2 = 0.0f, f3 = 0.0f, f4 = 0.0f, f5 = 0.0f;
        float sum_r = 0.0f, sum_r2 = 0.0f;
        float max_abs = 0.0f;
        for (int t = 0; t < 62; t++) {
            float val = r[t];
            float abs_val = fabsf(val);
            sum_r += val;
            sum_r2 += val * val;
            if (abs_val > max_abs) max_abs = abs_val;
        }
        f1 = sum_r2 / 62.0f;
        f2 = max_abs;
        for (int t = 0; t < 62; t++) f3 += fabsf(r[t]);
        f3 /= 62.0f;
        float mean_r = sum_r / 62.0f;
        f4 = sqrtf(fmaxf(0.0f, sum_r2 / 62.0f - mean_r * mean_r));
        float num = 0.0f, den = 0.0f;
        for (int t = 1; t < 62; t++) {
            num += r[t] * r[t-1];
            den += r[t-1] * r[t-1];
        }
        f5 = (den > 1e-8f) ? num / den : 0.0f;

        float logit = b;
        float feats[5] = {f1, f2, f3, f4, f5};
        for (int j = 0; j < 5; j++) {
            logit += w[j] * (feats[j] - feat_mean[j]) / feat_std[j];
        }

        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```