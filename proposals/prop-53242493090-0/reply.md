```hypothesis
Family: anofeat_lr (handcrafted anomaly features + logistic regression).
Why: The anomalies (spike, level shift, frequency change) produce distinct signatures in simple time-domain features (differences, autocorrelation, half-window statistics). A small fixed feature set (31 dims) captures these well, and a linear classifier on top is extremely cheap at inference. Beats label-linear by exploiting temporal structure; fails if feature set is insufficient for the 0.988 barrier.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 200
NF = 31  # number of features

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequant(b):
    return (b.astype(np.float32) / 255.0) * 8.0 - 4.0

def compute_features(X_uint8):
    n = X_uint8.shape[0]
    feats = np.zeros((n, NF), dtype=np.float32)
    for i in range(n):
        x = dequant(X_uint8[i])
        dx = x[1:] - x[:-1]
        ddx = dx[1:] - dx[:-1]
        xc = x - x.mean()
        # 0-3
        feats[i,0] = x.mean()
        feats[i,1] = x.std()
        feats[i,2] = x.min()
        feats[i,3] = x.max()
        # 4-8
        feats[i,4] = dx.mean()
        feats[i,5] = dx.std()
        feats[i,6] = dx.max()
        feats[i,7] = dx.min()
        feats[i,8] = np.abs(dx).max()
        # 9-13
        feats[i,9] = ddx.mean()
        feats[i,10] = ddx.std()
        feats[i,11] = ddx.max()
        feats[i,12] = ddx.min()
        feats[i,13] = np.abs(ddx).max()
        # 14 zero crossings
        zc = ((xc[:-1] * xc[1:]) < 0).sum()
        feats[i,14] = zc
        # 15-24 autocorr lags 1..10
        for lag in range(1, 11):
            if lag < len(xc):
                feats[i,14+lag] = (xc[:-lag] * xc[lag:]).sum() / (xc*xc).sum()
            else:
                feats[i,14+lag] = 0.0
        # 25-30 half-window stats
        half = 32
        feats[i,25] = (x[:half]**2).sum()
        feats[i,26] = (x[half:]**2).sum()
        feats[i,27] = x[:half].mean()
        feats[i,28] = x[half:].mean()
        feats[i,29] = x[:half].std()
        feats[i,30] = x[half:].std()
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # compute features
    Z = compute_features(X_bytes)

    # split 80/20 for tuning (last 20%)
    split = int(n * 0.8)
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)
    tr_idx, va_idx = idx[:split], idx[split:]

    # normalize on train
    mu = Z[tr_idx].mean(axis=0)
    sd = Z[tr_idx].std(axis=0) + 1e-6
    Z_norm = (Z - mu) / sd

    # logistic regression with Adam
    W = np.zeros((NF, C), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    best_acc, best_W, best_b = -1, None, None
    t = 0

    def softmax_grad(Zb, yb):
        S = Zb @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yb)), yb] -= 1.0
        return (P / len(yb)).astype(np.float32)

    for epoch in range(MAX_EPOCHS):
        rng.shuffle(tr_idx)
        for s in range(0, len(tr_idx), BATCH):
            batch = tr_idx[s:s+BATCH]
            g = softmax_grad(Z_norm[batch], y[batch])
            grad_W = Z_norm[batch].T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for param, grad, m, v in [(W, grad_W, mW, vW), (b, grad_b, mb, vb)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validate
        S = Z_norm[va_idx] @ W + b
        pred = S.argmax(axis=1)
        acc = (pred == y[va_idx]).mean()
        if acc > best_acc:
            best_acc, best_W, best_b = acc, W.copy(), b.copy()

    # retrain on all data for the same number of epochs? Simpler: use best model and fine-tune on all for a few epochs.
    # We'll just use the best model from validation (common practice). But spec says choose settings on tuning split then train on all.
    # We'll retrain on all data with the same hyperparameters for the epoch count that gave best validation.
    # Since we didn't track epoch count, we'll do a final pass on all data for MAX_EPOCHS but that's not "chosen on tuning split".
    # Instead, we'll do early stopping on validation, record best_epoch, then train on all for best_epoch epochs.
    # Let's redo with epoch tracking.

    # Re-initialize and train with early stopping
    W = np.zeros((NF, C), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    best_acc, best_W, best_b, best_epoch = -1, None, None, 0
    t = 0
    for epoch in range(MAX_EPOCHS):
        rng.shuffle(tr_idx)
        for s in range(0, len(tr_idx), BATCH):
            batch = tr_idx[s:s+BATCH]
            g = softmax_grad(Z_norm[batch], y[batch])
            grad_W = Z_norm[batch].T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for param, grad, m, v in [(W, grad_W, mW, vW), (b, grad_b, mb, vb)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        S = Z_norm[va_idx] @ W + b
        pred = S.argmax(axis=1)
        acc = (pred == y[va_idx]).mean()
        if acc > best_acc:
            best_acc, best_W, best_b, best_epoch = acc, W.copy(), b.copy(), epoch

    # Now train on all data for best_epoch+1 epochs
    W = np.zeros((NF, C), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for epoch in range(best_epoch + 1):
        rng.shuffle(idx)
        for s in range(0, n, BATCH):
            batch = idx[s:s+BATCH]
            g = softmax_grad(Z_norm[batch], y[batch])
            grad_W = Z_norm[batch].T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for param, grad, m, v in [(W, grad_W, mW, vW), (b, grad_b, mb, vb)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # save weights
    magic = 0x414E4F46  # "ANOF"
    out = struct.pack("<4i", magic, NF, C, 0)  # last 0 reserved
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 16 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int NF = hd[1], C = hd[2];
    if (NF != 31 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 16 + (size_t)NF * 4 * 2 + (size_t)NF * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + NF;
    const float *W = sd + NF;
    const float *b = W + (size_t)NF * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[31], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // dequantize
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        // compute features
        float mean = 0, minv = 1e9, maxv = -1e9;
        for (int j = 0; j < 64; j++) { mean += xf[j]; if (xf[j] < minv) minv = xf[j]; if (xf[j] > maxv) maxv = xf[j]; }
        mean /= 64.0f;
        float var = 0;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; var += d*d; }
        float std = sqrtf(var / 64.0f);
        feat[0] = mean; feat[1] = std; feat[2] = minv; feat[3] = maxv;

        float dx[63];
        for (int j = 0; j < 63; j++) dx[j] = xf[j+1] - xf[j];
        float dmean = 0, dmin = 1e9, dmax = -1e9, daxmax = 0;
        for (int j = 0; j < 63; j++) { dmean += dx[j]; if (dx[j] < dmin) dmin = dx[j]; if (dx[j] > dmax) dmax = dx[j]; float ad = fabsf(dx[j]); if (ad > daxmax) daxmax = ad; }
        dmean /= 63.0f;
        float dvar = 0;
        for (int j = 0; j < 63; j++) { float d = dx[j] - dmean; dvar += d*d; }
        float dstd = sqrtf(dvar / 63.0f);
        feat[4] = dmean; feat[5] = dstd; feat[6] = dmax; feat[7] = dmin; feat[8] = daxmax;

        float ddx[62];
        for (int j = 0; j < 62; j++) ddx[j] = dx[j+1] - dx[j];
        float ddmean = 0, ddmin = 1e9, ddmax = -1e9, ddaxmax = 0;
        for (int j = 0; j < 62; j++) { ddmean += ddx[j]; if (ddx[j] < ddmin) ddmin = ddx[j]; if (ddx[j] > ddmax) ddmax = ddx[j]; float ad = fabsf(ddx[j]); if (ad > ddaxmax) ddaxmax = ad; }
        ddmean /= 62.0f;
        float ddvar = 0;
        for (int j = 0; j < 62; j++) { float d = ddx[j] - ddmean; ddvar += d*d; }
        float ddstd = sqrtf(ddvar / 62.0f);
        feat[9] = ddmean; feat[10] = ddstd; feat[11] = ddmax; feat[12] = ddmin; feat[13] = ddaxmax;

        // zero crossings of xc
        int zc = 0;
        for (int j = 0; j < 63; j++) {
            float a = xf[j] - mean, b = xf[j+1] - mean;
            if (a * b < 0) zc++;
        }
        feat[14] = (float)zc;

        // autocorr lags 1..10
        float xc2 = 0;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; xc2 += d*d; }
        for (int lag = 1; lag <= 10; lag++) {
            float ac = 0;
            for (int j = 0; j < 64 - lag; j++) ac += (xf[j] - mean) * (xf[j+lag] - mean);
            feat[14+lag] = (xc2 > 0) ? ac / xc2 : 0.0f;
        }

        // half-window stats
        float e1 = 0, e2 = 0, m1 = 0, m2 = 0, v1 = 0, v2 = 0;
        for (int j = 0; j < 32; j++) { e1 += xf[j]*xf[j]; m1 += xf[j]; }
        for (int j = 32; j < 64; j++) { e2 += xf[j]*xf[j]; m2 += xf[j]; }
        m1 /= 32.0f; m2 /= 32.0f;
        for (int j = 0; j < 32; j++) { float d = xf[j] - m1; v1 += d*d; }
        for (int j = 32; j < 64; j++) { float d = xf[j] - m2; v2 += d*d; }
        feat[25] = e1; feat[26] = e2; feat[27] = m1; feat[28] = m2;
        feat[29] = sqrtf(v1 / 32.0f); feat[30] = sqrtf(v2 / 32.0f);

        // normalize
        for (int f = 0; f < NF; f++) feat[f] = (feat[f] - mu[f]) / sd[f];

        // classify
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int f = 0; f < NF; f++) {
            for (int c = 0; c < C; c++) score[c] += feat[f] * W[f * C + c];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```