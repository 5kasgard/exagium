```hypothesis
Hand-crafted temporal features (first/second differences, autocorrelation, outlier fractions) directly target the three anomaly types: spikes (large 1st diff), level shifts (mean/range change), frequency changes (2nd diff/zero-crossings). Logistic regression on 16 normalized features should beat label-linear's 0.9695 at ~1k instructions/item. Failure implies anomalies need nonlinear feature interactions.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 0.1, 1e-4, 256, 200
N_FEAT = 16

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):
    n, d = X.shape
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    x = X.astype(np.float32)
    dx = np.diff(x, axis=1)
    ddx = np.diff(dx, axis=1)
    f[:, 0] = x.mean(axis=1)
    f[:, 1] = x.std(axis=1)
    f[:, 2] = x.max(axis=1) - x.min(axis=1)
    f[:, 3] = dx.max(axis=1)
    f[:, 4] = dx.min(axis=1)
    f[:, 5] = np.abs(dx).max(axis=1)
    f[:, 6] = np.abs(dx).mean(axis=1)
    f[:, 7] = dx.std(axis=1)
    f[:, 8] = ddx.max(axis=1)
    f[:, 9] = ddx.min(axis=1)
    f[:, 10] = np.abs(ddx).mean(axis=1)
    zero_cross = ((dx[:, :-1] * dx[:, 1:]) < 0).sum(axis=1)
    f[:, 11] = zero_cross.astype(np.float32)
    x_norm = x - x.mean(axis=1, keepdims=True)
    ac1 = (x_norm[:, :-1] * x_norm[:, 1:]).sum(axis=1) / (x_norm**2).sum(axis=1).clip(1e-6)
    ac2 = (x_norm[:, :-2] * x_norm[:, 2:]).sum(axis=1) / (x_norm**2).sum(axis=1).clip(1e-6)
    f[:, 12] = ac1
    f[:, 13] = ac2
    mu, sd = f[:, 0:1], f[:, 1:2].clip(1e-6)
    f[:, 14] = ((x > mu + 2*sd).sum(axis=1)).astype(np.float32) / d
    f[:, 15] = ((x < mu - 2*sd).sum(axis=1)).astype(np.float32) / d
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = compute_features(X)
    rng = np.random.default_rng(SEED)
    mu, sd = F.mean(axis=0), F.std(axis=0).clip(1e-6)
    Z = (F - mu) / sd
    n, k = Z.shape
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            gW = z.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            t += 1
            b1, b2 = 0.9, 0.999
            mW = b1 * mW + (1-b1) * gW; vW = b2 * vW + (1-b2) * gW * gW
            mb = b1 * mb + (1-b1) * gb; vb = b2 * vb + (1-b2) * gb * gb
            mW_hat = mW / (1 - b1**t); vW_hat = vW / (1 - b2**t)
            mb_hat = mb / (1 - b1**t); vb_hat = vb / (1 - b2**t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + 1e-8)
    out = struct.pack("<3i", 0x414E4F46, N_FEAT, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights\n"); return 3; }
    int K = hd[1], C = hd[2];
    if (K != 16 || C != 2 || nw != 12 + 4L*(K + K + K*C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float*)(hd + 3);
    const float *sd = mu + K;
    const float *W = sd + K;
    const float *b = W + (long)K * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], z[16], logit[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        float sum = 0, sum2 = 0, xmin = 255, xmax = 0;
        for (int j = 0; j < 64; j++) { float v = xi[j]; sum += v; sum2 += v*v; if (v < xmin) xmin = v; if (v > xmax) xmax = v; }
        float mean = sum / 64.0f;
        float var = sum2/64.0f - mean*mean; if (var < 0) var = 0;
        float std = sqrtf(var);
        feat[0] = mean; feat[1] = std; feat[2] = xmax - xmin;
        float dx_prev = xi[1] - xi[0];
        float dx_max = dx_prev, dx_min = dx_prev, dx_abs_sum = fabsf(dx_prev);
        float dx_sum2 = dx_prev*dx_prev;
        int zero_cross = 0;
        float ddx_max = -1e9, ddx_min = 1e9, ddx_abs_sum = 0;
        for (int j = 1; j < 63; j++) {
            float dx = xi[j+1] - xi[j];
            float ddx = dx - dx_prev;
            if (dx > dx_max) dx_max = dx;
            if (dx < dx_min) dx_min = dx;
            dx_abs_sum += fabsf(dx);
            dx_sum2 += dx*dx;
            if (ddx > ddx_max) ddx_max = ddx;
            if (ddx < ddx_min) ddx_min = ddx;
            ddx_abs_sum += fabsf(ddx);
            if (dx * dx_prev < 0) zero_cross++;
            dx_prev = dx;
        }
        feat[3] = dx_max; feat[4] = dx_min; feat[5] = fabsf(dx_max) > fabsf(dx_min) ? fabsf(dx_max) : fabsf(dx_min);
        feat[6] = dx_abs_sum / 63.0f;
        float dx_var = dx_sum2/63.0f - (dx_abs_sum/63.0f)*(dx_abs_sum/63.0f); if (dx_var < 0) dx_var = 0;
        feat[7] = sqrtf(dx_var);
        feat[8] = ddx_max; feat[9] = ddx_min; feat[10] = ddx_abs_sum / 62.0f;
        feat[11] = (float)zero_cross;
        float ac1_num = 0, ac2_num = 0, ac_den = 0;
        for (int j = 0; j < 64; j++) {
            float xc = xi[j] - mean;
            ac_den += xc*xc;
            if (j < 63) ac1_num += xc * (xi[j+1] - mean);
            if (j < 62) ac2_num += xc * (xi[j+2] - mean);
        }
        feat[12] = ac_den > 1e-6 ? ac1_num / ac_den : 0;
        feat[13] = ac_den > 1e-6 ? ac2_num / ac_den : 0;
        float hi = mean + 2*std, lo = mean - 2*std;
        int cnt_hi = 0, cnt_lo = 0;
        for (int j = 0; j < 64; j++) { if (xi[j] > hi) cnt_hi++; if (xi[j] < lo) cnt_lo++; }
        feat[14] = cnt_hi / 64.0f; feat[15] = cnt_lo / 64.0f;
        for (int j = 0; j < 16; j++) z[j] = (feat[j] - mu[j]) / sd[j];
        logit[0] = b[0]; logit[1] = b[1];
        for (int j = 0; j < 16; j++) {
            logit[0] += z[j] * W[j*2 + 0];
            logit[1] += z[j] * W[j*2 + 1];
        }
        unsigned char best = logit[1] > logit[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```