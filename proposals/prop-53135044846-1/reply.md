```hypothesis
Family: label-tfeat (temporal-feature logistic regression). The anomaly task contains three temporal patterns (spike, level shift, frequency change) in 64-sample quantized sinusoids. Linear models on raw bytes ignore temporal structure; handcrafted features (differences, autocorrelations, windowed statistics) capture these anomalies directly. A logistic regression on 20 such features should exceed label-linear's 0.9695 accuracy at ~5k instructions/item. Failure: accuracy ≤ 0.970 on dev.
```
```python
"""label-tfeat: temporal-feature logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Extracts 20 temporal features per 64-byte window, normalizes, trains logistic regression with Adam.
Exports: magic 0x54464531, n_feat(20), feat_mean[20], feat_std[20], weight[20], bias."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-3, 64, 200000, 200


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=1)
    std = Xf.std(axis=1) + 1e-6
    minv = Xf.min(axis=1)
    maxv = Xf.max(axis=1)

    diff1 = Xf[:, 1:] - Xf[:, :-1]           # (n, 63)
    max_d1 = diff1.max(axis=1)
    min_d1 = diff1.min(axis=1)
    max_abs_d1 = np.abs(diff1).max(axis=1)
    std_d1 = diff1.std(axis=1) + 1e-6
    spike_count = (np.abs(diff1) > 30).sum(axis=1).astype(np.float32)

    diff2 = diff1[:, 1:] - diff1[:, :-1]     # (n, 62)
    max_d2 = diff2.max(axis=1)
    min_d2 = diff2.min(axis=1)
    max_abs_d2 = np.abs(diff2).max(axis=1)
    std_d2 = diff2.std(axis=1) + 1e-6

    mid = 31
    mean_d1_first = diff1[:, :mid].mean(axis=1)
    mean_d1_second = diff1[:, mid:].mean(axis=1)
    level_shift = np.abs(mean_d1_first - mean_d1_second)

    win_size = 62 // 8
    abs_d2 = np.abs(diff2)
    var_abs_d2 = np.zeros(n, np.float32)
    for w in range(8):
        s = w * win_size
        e = 62 if w == 7 else s + win_size
        if e > s:
            m = abs_d2[:, s:e].mean(axis=1, keepdims=True)
            var_abs_d2 += ((abs_d2[:, s:e] - m) ** 2).mean(axis=1)

    Xc = Xf - mean[:, None]
    Xc_norm = np.sum(Xc ** 2, axis=1) + 1e-6
    ac1 = np.sum(Xc[:, :-1] * Xc[:, 1:], axis=1) / Xc_norm
    ac2 = np.sum(Xc[:, :-2] * Xc[:, 2:], axis=1) / Xc_norm
    ac3 = np.sum(Xc[:, :-3] * Xc[:, 3:], axis=1) / Xc_norm

    zc = ((diff1[:, :-1] * diff1[:, 1:]) < 0).sum(axis=1).astype(np.float32)
    energy_hf = np.sum(diff2 ** 2, axis=1)
    ratio1 = max_abs_d1 / std_d1
    ratio2 = max_abs_d2 / std_d2

    feats = np.column_stack([
        mean, std, minv, maxv,
        max_d1, min_d1, max_abs_d1,
        max_d2, min_d2, max_abs_d2,
        spike_count, level_shift, var_abs_d2,
        ac1, ac2, ac3,
        zc, energy_hf, ratio1, ratio2
    ])
    return feats.astype(np.float32)  # (n, 20)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    F = extract_features(X)
    n, d = F.shape
    assert d == 20

    # normalize features
    feat_mean = F.mean(axis=0)
    feat_std = F.std(axis=0) + 1e-6
    Z = (F - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    w = (rng.uniform(-1, 1, d) * math.sqrt(2.0 / d)).astype(np.float32)
    b = np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_b, v_b = np.float32(0.0), np.float32(0.0)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ w + b
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = p - yy
            gw = (z.T @ grad) / len(yy) + L2 * w
            gb = grad.mean()
            t += 1
            # Adam
            m_w = 0.9 * m_w + 0.1 * gw
            v_w = 0.999 * v_w + 0.001 * gw * gw
            m_b = 0.9 * m_b + 0.1 * gb
            v_b = 0.999 * v_b + 0.001 * gb * gb
            m_w_hat = m_w / (1 - 0.9 ** t)
            v_w_hat = v_w / (1 - 0.999 ** t)
            m_b_hat = m_b / (1 - 0.9 ** t)
            v_b_hat = v_b / (1 - 0.999 ** t)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + 1e-8)
            b -= LR * m_b_hat / (np.sqrt(v_b_hat) + 1e-8)

    # export
    magic = 0x54464531  # 'TFE1'
    out = struct.pack("<2i", magic, d)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-tfeat infer: ./infer weights.bin in.rec N
 * Computes 20 temporal features from 64-byte window, normalizes, logistic decision. */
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
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x54464531) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1];
    if (d != 20 || nw != 8 + 4 * d * 3 + 4) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *feat_mean = (const float *)(hd + 2);
    const float *feat_std  = feat_mean + d;
    const float *weight    = feat_std  + d;
    const float *bias      = weight    + d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        /* mean, std, min, max */
        float mean = 0.0f, minv = xf[0], maxv = xf[0];
        for (int j = 0; j < 64; j++) { mean += xf[j]; if (xf[j] < minv) minv = xf[j]; if (xf[j] > maxv) maxv = xf[j]; }
        mean /= 64.0f;
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; var += d * d; }
        float std = sqrtf(var / 64.0f) + 1e-6f;

        /* centered */
        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = xf[j] - mean;

        /* first differences */
        float diff1[63];
        float max_d1 = xf[1]-xf[0], min_d1 = xf[1]-xf[0], max_abs_d1 = fabsf(xf[1]-xf[0]);
        float sum_d1 = 0.0f, sum_d1_sq = 0.0f;
        int spike_count = 0;
        for (int j = 0; j < 63; j++) {
            diff1[j] = xf[j+1] - xf[j];
            if (diff1[j] > max_d1) max_d1 = diff1[j];
            if (diff1[j] < min_d1) min_d1 = diff1[j];
            float ad = fabsf(diff1[j]);
            if (ad > max_abs_d1) max_abs_d1 = ad;
            sum_d1 += diff1[j];
            sum_d1_sq += diff1[j] * diff1[j];
            if (ad > 30.0f) spike_count++;
        }
        float mean_d1 = sum_d1 / 63.0f;
        float std_d1 = sqrtf(sum_d1_sq / 63.0f - mean_d1 * mean_d1) + 1e-6f;

        /* second differences */
        float diff2[62];
        float max_d2 = diff1[1]-diff1[0], min_d2 = diff1[1]-diff1[0], max_abs_d2 = fabsf(diff1[1]-diff1[0]);
        float sum_d2 = 0.0f, sum_d2_sq = 0.0f;
        for (int j = 0; j < 62; j++) {
            diff2[j] = diff1[j+1] - diff1[j];
            if (diff2[j] > max_d2) max_d2 = diff2[j];
            if (diff2[j] < min_d2) min_d2 = diff2[j];
            float ad = fabsf(diff2[j]);
            if (ad > max_abs_d2) max_abs_d2 = ad;
            sum_d2 += diff2[j];
            sum_d2_sq += diff2[j] * diff2[j];
        }
        float mean_d2 = sum_d2 / 62.0f;
        float std_d2 = sqrtf(sum_d2_sq / 62.0f - mean_d2 * mean_d2) + 1e-6f;

        /* level shift indicator */
        float mean_d1_first = 0.0f, mean_d1_second = 0.0f;
        for (int j = 0; j < 31; j++) mean_d1_first += diff1[j];
        for (int j = 31; j < 63; j++) mean_d1_second += diff1[j];
        mean_d1_first /= 31.0f; mean_d1_second /= 32.0f;
        float level_shift = fabsf(mean_d1_first - mean_d1_second);

        /* variance of |diff2| in 8 windows */
        float var_abs_d2 = 0.0f;
        for (int w = 0; w < 8; w++) {
            int start = w * 7;
            int end = (w == 7) ? 62 : start + 7;
            int cnt = end - start;
            if (cnt <= 0) continue;
            float sum = 0.0f, sum_sq = 0.0f;
            for (int j = start; j < end; j++) {
                float ad = fabsf(diff2[j]);
                sum += ad; sum_sq += ad * ad;
            }
            float m = sum / cnt;
            var_abs_d2 += (sum_sq / cnt - m * m);
        }
        var_abs_d2 /= 8.0f;

        /* autocorrelations */
        float ac1 = 0.0f, ac2 = 0.0f, ac3 = 0.0f;
        for (int j = 0; j < 63; j++) ac1 += xc[j] * xc[j+1];
        for (int j = 0; j < 62; j++) ac2 += xc[j] * xc[j+2];
        for (int j = 0; j < 61; j++) ac3 += xc[j] * xc[j+3];
        ac1 /= var; ac2 /= var; ac3 /= var;

        /* zero crossings of diff1 */
        int zc = 0;
        for (int j = 0; j < 62; j++) if (diff1[j] * diff1[j+1] < 0.0f) zc++;

        /* high-frequency energy */
        float energy_hf = 0.0f;
        for (int j = 0; j < 62; j++) energy_hf += diff2[j] * diff2[j];

        /* ratios */
        float ratio1 = max_abs_d1 / std_d1;
        float ratio2 = max_abs_d2 / std_d2;

        /* feature vector */
        float feats[20] = {
            mean, std, minv, maxv,
            max_d1, min_d1, max_abs_d1,
            max_d2, min_d2, max_abs_d2,
            (float)spike_count, level_shift, var_abs_d2,
            ac1, ac2, ac3,
            (float)zc, energy_hf, ratio1, ratio2
        };

        /* normalize and logistic */
        float logit = bias[0];
        for (int j = 0; j < 20; j++) {
            float f = (feats[j] - feat_mean[j]) / feat_std[j];
            logit += f * weight[j];
        }
        out_byte = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```