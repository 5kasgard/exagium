```hypothesis
Family: label-feat-linear. A linear model on 19 hand-crafted temporal features (mean, std, range, first/second difference statistics, autocorrelations, zero-crossing rate, energy measures) extracted from each 64-sample window. Anomalies (spikes, level shifts, frequency changes) manifest strongly in these non-linear feature combinations, which a linear model on raw bytes cannot capture. If dev accuracy does not exceed label-linear, the features are insufficiently discriminative or the linear separator is inadequate.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8
    Xf = X.astype(np.float32)
    n = Xf.shape[0]
    feats = []
    # 1 mean, 2 std, 3 max, 4 min, 5 range
    feats.append(Xf.mean(axis=1))
    feats.append(Xf.std(axis=1))
    feats.append(Xf.max(axis=1))
    feats.append(Xf.min(axis=1))
    feats.append(Xf.max(axis=1) - Xf.min(axis=1))
    # first differences (63)
    diff1 = Xf[:, 1:] - Xf[:, :-1]
    feats.append(diff1.mean(axis=1))
    feats.append(diff1.std(axis=1))
    feats.append(np.abs(diff1).max(axis=1))
    # second differences (62)
    diff2 = diff1[:, 1:] - diff1[:, :-1]
    feats.append(diff2.mean(axis=1))
    feats.append(diff2.std(axis=1))
    feats.append(np.abs(diff2).max(axis=1))
    # autocorrelation lag 1 and 2 on centered signal
    Xc = Xf - Xf.mean(axis=1, keepdims=True)
    denom = (Xc**2).sum(axis=1) + 1e-8
    ac1 = (Xc[:, :-1] * Xc[:, 1:]).sum(axis=1) / denom
    ac2 = (Xc[:, :-2] * Xc[:, 2:]).sum(axis=1) / denom
    feats.append(ac1)
    feats.append(ac2)
    # zero-crossing rate of centered signal
    zc = ((Xc[:, :-1] * Xc[:, 1:]) < 0).sum(axis=1) / 63.0
    feats.append(zc)
    # energy high freq (sum squared diff1)
    feats.append((diff1**2).sum(axis=1))
    # energy low freq (sum squared centered)
    feats.append((Xc**2).sum(axis=1))
    # mean absolute value
    feats.append(np.abs(Xf).mean(axis=1))
    # max absolute centered
    feats.append(np.abs(Xc).max(axis=1))
    # sum absolute first differences
    feats.append(np.abs(diff1).sum(axis=1))
    F = np.stack(feats, axis=1)  # (n, 19)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    F = compute_features(X)
    n, nfeat = F.shape

    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = (F - f_mean) / f_std

    W = (rng.uniform(-1, 1, (nfeat, C)) * math.sqrt(6.0 / nfeat)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x46454C31  # "FEL1"
    out = struct.pack("<3i", magic, nfeat, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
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

static void compute_features(const unsigned char *x, float *feat) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];

    float sum = 0.0f, sum2 = 0.0f;
    float maxv = xf[0], minv = xf[0];
    for (int i = 0; i < 64; i++) {
        float v = xf[i];
        sum += v; sum2 += v * v;
        if (v > maxv) maxv = v;
        if (v < minv) minv = v;
    }
    float mean = sum / 64.0f;
    float variance = sum2 / 64.0f - mean * mean;
    float std = variance > 0 ? sqrtf(variance) : 0.0f;

    feat[0] = mean;
    feat[1] = std;
    feat[2] = maxv;
    feat[3] = minv;
    feat[4] = maxv - minv;

    float diff1[63];
    float sum_d1 = 0.0f, sum2_d1 = 0.0f, max_abs_d1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = xf[i+1] - xf[i];
        diff1[i] = d;
        sum_d1 += d;
        sum2_d1 += d * d;
        float ad = fabsf(d);
        if (ad > max_abs_d1) max_abs_d1 = ad;
    }
    feat[5] = sum_d1 / 63.0f;
    feat[6] = sqrtf(fmaxf(0.0f, sum2_d1 / 63.0f - feat[5]*feat[5]));
    feat[7] = max_abs_d1;

    float diff2[62];
    float sum_d2 = 0.0f, sum2_d2 = 0.0f, max_abs_d2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d = diff1[i+1] - diff1[i];
        diff2[i] = d;
        sum_d2 += d;
        sum2_d2 += d * d;
        float ad = fabsf(d);
        if (ad > max_abs_d2) max_abs_d2 = ad;
    }
    feat[8] = sum_d2 / 62.0f;
    feat[9] = sqrtf(fmaxf(0.0f, sum2_d2 / 62.0f - feat[8]*feat[8]));
    feat[10] = max_abs_d2;

    float xc[64];
    for (int i = 0; i < 64; i++) xc[i] = xf[i] - mean;
    float denom = 0.0f;
    for (int i = 0; i < 64; i++) denom += xc[i] * xc[i];
    denom += 1e-8f;

    float ac1_num = 0.0f, ac2_num = 0.0f;
    for (int i = 0; i < 63; i++) ac1_num += xc[i] * xc[i+1];
    for (int i = 0; i < 62; i++) ac2_num += xc[i] * xc[i+2];
    feat[11] = ac1_num / denom;
    feat[12] = ac2_num / denom;

    int zc = 0;
    for (int i = 0; i < 63; i++) if (xc[i] * xc[i+1] < 0) zc++;
    feat[13] = (float)zc / 63.0f;

    float energy_hf = 0.0f;
    for (int i = 0; i < 63; i++) energy_hf += diff1[i] * diff1[i];
    feat[14] = energy_hf;

    float energy_lf = 0.0f;
    for (int i = 0; i < 64; i++) energy_lf += xc[i] * xc[i];
    feat[15] = energy_lf;

    float mean_abs = 0.0f;
    for (int i = 0; i < 64; i++) mean_abs += fabsf(xf[i]);
    feat[16] = mean_abs / 64.0f;

    float max_abs_xc = 0.0f;
    for (int i = 0; i < 64; i++) {
        float a = fabsf(xc[i]);
        if (a > max_abs_xc) max_abs_xc = a;
    }
    feat[17] = max_abs_xc;

    float sum_abs_d1 = 0.0f;
    for (int i = 0; i < 63; i++) sum_abs_d1 += fabsf(diff1[i]);
    feat[18] = sum_abs_d1;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x46454C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int nfeat = hd[1], C = hd[2];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 12 + 4L * nfeat * 2 + 4L * nfeat * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *f_mean = (float *)(hd + 3);
    float *f_std = f_mean + nfeat;
    float *W = f_std + nfeat;
    float *b = W + (long)nfeat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[19];
    float *norm = malloc(sizeof(float) * nfeat);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < nfeat; j++) norm[j] = (feat[j] - f_mean[j]) / f_std[j];
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < nfeat; j++) sum += norm[j] * W[(long)j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```