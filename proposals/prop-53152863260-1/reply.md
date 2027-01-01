```hypothesis
Family: tsfeat (Time Series Features + 2-layer MLP). The 64-byte windows are quantized time series where anomalies (spikes, level shifts, frequency changes) manifest as distinct statistical signatures. Hand-crafted temporal features (moments, quantiles via histogram, difference statistics, autocorrelation, CUSUM) capture these signatures more efficiently than per-position embeddings. A small MLP (23→64→2) on normalized features should exceed label-linear (0.9695) and approach the 0.9880 frontier at ~5k instructions/item. Failure mode: if features miss the frequency-change signature, accuracy stalls near 0.97.
```
```python
"""tsfeat: Time Series Features + 2-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Computes 23 temporal features per 64-byte window, standardizes, trains 23->64->2 MLP with Adam.
Exports: magic 0x54534654, n_feat, n_hidden, n_classes; float32 feat_mean[n_feat], feat_inv_std[n_feat],
W1[n_feat*n_hidden], b1[n_hidden], W2[n_hidden*n_classes], b2[n_classes] (all little-endian)."""
import json, math, struct, sys

import numpy as np

N_FEAT = 23
N_HIDDEN = 64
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
    F = np.zeros((n, N_FEAT), dtype=np.float32)
    for i in range(n):
        x = X[i].astype(np.float32)
        # Histogram (256 bins)
        hist = np.bincount(X[i], minlength=256).astype(np.float32)
        cnt = hist.sum()
        if cnt == 0:
            continue
        # Basic moments from histogram
        bins = np.arange(256, dtype=np.float32)
        mean = (hist * bins).sum() / cnt
        diff = bins - mean
        var = (hist * diff * diff).sum() / cnt
        std = math.sqrt(var + 1e-8)
        skew = (hist * diff ** 3).sum() / (cnt * std ** 3 + 1e-8)
        kurt = (hist * diff ** 4).sum() / (cnt * std ** 4 + 1e-8) - 3.0
        # Quantiles from cumulative histogram
        cum = np.cumsum(hist)
        def quantile(q):
            target = q * cnt
            idx = np.searchsorted(cum, target, side='left')
            return float(np.clip(idx, 0, 255))
        q10, q25, q50, q75, q90 = quantile(0.1), quantile(0.25), quantile(0.5), quantile(0.75), quantile(0.9)
        # Min/max from histogram
        nz = np.where(hist > 0)[0]
        vmin = float(nz[0]) if len(nz) else 0.0
        vmax = float(nz[-1]) if len(nz) else 0.0
        # Differences
        d1 = x[1:] - x[:-1]          # 63
        d2 = d1[1:] - d1[:-1]        # 62
        m1, s1 = d1.mean(), d1.std() + 1e-8
        m2, s2 = d2.mean(), d2.std() + 1e-8
        max_d1, min_d1 = d1.max(), d1.min()
        max_abs_d1 = max(abs(max_d1), abs(min_d1))
        max_abs_d2 = np.abs(d2).max()
        # Zero crossing rate of d1
        zc = ((d1[:-1] * d1[1:]) < 0).sum() / 62.0
        # Autocorrelation lag 1, 2
        xc = x - mean
        denom = (xc * xc).sum() + 1e-8
        ac1 = (xc[:-1] * xc[1:]).sum() / denom
        ac2 = (xc[:-2] * xc[2:]).sum() / denom
        # CUSUM max deviation
        cs = np.cumsum(xc)
        cusum_max = max(cs.max(), -cs.min())
        # Pack features
        F[i] = [mean, std, vmin, vmax, q10, q25, q50, q75, q90,
                m1, s1, max_d1, min_d1, max_abs_d1,
                m2, s2, max_abs_d2,
                zc, ac1, ac2, cusum_max, skew, kurt]
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2 and X.shape[1] == 64

    # Compute features
    F = compute_features(X)
    # Standardize on all training data
    feat_mean = F.mean(axis=0).astype(np.float32)
    feat_std = F.std(axis=0).astype(np.float32)
    feat_std[feat_std < 1e-6] = 1.0
    feat_inv_std = (1.0 / feat_std).astype(np.float32)
    Z = ((F - feat_mean) * feat_inv_std).astype(np.float32)

    n, k = Z.shape
    assert k == N_FEAT

    rng = np.random.default_rng(SEED)
    # Xavier init
    W1 = (rng.uniform(-1, 1, (k, N_HIDDEN)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(N_HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (N_HIDDEN, C)) * math.sqrt(6.0 / N_HIDDEN)).astype(np.float32)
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
            # Forward
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            g = softmax_grad(logits, yy)
            # Backward
            gW2 = h_relu.T @ g + L2 * W2
            gb2 = g.sum(0)
            gh = g @ W2.T
            gh[h <= 0] = 0.0  # ReLU mask
            gW1 = z.T @ gh + L2 * W1
            gb1 = gh.sum(0)
            grads = [gW1, gb1, gW2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x54534654  # "TSFT"
    out = struct.pack("<4i", magic, N_FEAT, N_HIDDEN, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_inv_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* tsfeat inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (time series). Output: 1 byte class (0/1).
 * Weight format: magic 0x54534654, n_feat, n_hidden, n_classes (int32 each),
 * then float32 arrays: feat_mean[n_feat], feat_inv_std[n_feat],
 * W1[n_feat*n_hidden], b1[n_hidden], W2[n_hidden*n_classes], b2[n_classes].
 * All little-endian. Single-threaded, no allocations in hot loop. */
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
    if (nw < 16 || hd[0] != 0x54534654) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], n_hidden = hd[2], n_classes = hd[3];
    if (n_feat != 23 || n_hidden != 64 || n_classes != 2) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 16
        + 4L * n_feat * 2
        + 4L * n_feat * n_hidden
        + 4L * n_hidden
        + 4L * n_hidden * n_classes
        + 4L * n_classes;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_inv_std = feat_mean + n_feat;
    const float *W1 = feat_inv_std + n_feat;
    const float *b1 = W1 + (long)n_feat * n_hidden;
    const float *W2 = b1 + n_hidden;
    const float *b2 = W2 + (long)n_hidden * n_classes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float feat[23];
    float hidden[64];
    float logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* ---- Feature extraction (single pass where possible) ---- */
        /* Histogram */
        int hist[256] = {0};
        long sum = 0, sum_sq = 0, sum_cb = 0, sum_4 = 0;
        int vmin = 255, vmax = 0;
        for (int j = 0; j < 64; j++) {
            int v = xi[j];
            hist[v]++;
            sum += v;
            vmin = v < vmin ? v : vmin;
            vmax = v > vmax ? v : vmax;
        }
        float cnt = 64.0f;
        float mean = sum / cnt;
        /* Second pass for central moments & differences */
        float m2 = 0, m3 = 0, m4 = 0;
        float d1_prev = 0, d1_max = -1e9, d1_min = 1e9, d1_sum = 0, d1_sq = 0;
        float d2_max_abs = 0, d2_sum = 0, d2_sq = 0;
        float xc_prev = xi[0] - mean;
        float xc_prev2 = 0;
        float ac1_num = 0, ac2_num = 0, denom = 0;
        float cs = 0, cs_max = 0;
        int zc = 0;

        for (int j = 0; j < 64; j++) {
            float xc = xi[j] - mean;
            float diff2 = xc * xc;
            float diff3 = diff2 * xc;
            m2 += diff2; m3 += diff3; m4 += diff2 * diff2;
            denom += diff2;

            if (j > 0) {
                float d1 = xc - xc_prev;  // first diff of centered = first diff of raw
                d1_sum += d1;
                d1_sq += d1 * d1;
                if (d1 > d1_max) d1_max = d1;
                if (d1 < d1_min) d1_min = d1;
                if (j > 1) {
                    float d2 = d1 - d1_prev;
                    d2_sum += d2;
                    d2_sq += d2 * d2;
                    float ad2 = d2 >= 0 ? d2 : -d2;
                    if (ad2 > d2_max_abs) d2_max_abs = ad2;
                }
                if (j > 1 && d1_prev * d1 < 0) zc++;
                ac1_num += xc_prev * xc;
            }
            if (j > 1) ac2_num += xc_prev2 * xc;
            xc_prev2 = xc_prev;
            xc_prev = xc;

            cs += xc;
            float acs = cs >= 0 ? cs : -cs;
            if (acs > cs_max) cs_max = acs;
            d1_prev = (j > 0) ? (xc - (xi[j-1] - mean)) : 0;
        }

        /* Quantiles from histogram */
        int cum = 0;
        float q10=0, q25=0, q50=0, q75=0, q90=0;
        int targets[5] = {(int)(0.1*cnt), (int)(0.25*cnt), (int)(0.5*cnt), (int)(0.75*cnt), (int)(0.9*cnt)};
        float *qptr[5] = {&q10, &q25, &q50, &q75, &q90};
        int ti = 0;
        for (int v = 0; v < 256 && ti < 5; v++) {
            cum += hist[v];
            while (ti < 5 && cum >= targets[ti]) {
                *qptr[ti] = (float)v;
                ti++;
            }
        }
        while (ti < 5) { *qptr[ti] = 255.0f; ti++; }

        float std = sqrtf(m2 / cnt + 1e-8f);
        float skew = (std > 1e-6) ? (m3 / cnt) / (std * std * std) : 0.0f;
        float kurt = (std > 1e-6) ? (m4 / cnt) / (std * std * std * std) - 3.0f : 0.0f;

        float m1 = d1_sum / 63.0f;
        float s1 = sqrtf(d1_sq / 63.0f - m1*m1 + 1e-8f);
        float max_abs_d1 = d1_max > -d1_min ? d1_max : -d1_min;
        float m2d = d2_sum / 62.0f;
        float s2 = sqrtf(d2_sq / 62.0f - m2d*m2d + 1e-8f);
        float zcr = zc / 62.0f;
        float ac1 = ac1_num / (denom + 1e-8f);
        float ac2 = ac2_num / (denom + 1e-8f);

        feat[0] = mean; feat[1] = std; feat[2] = (float)vmin; feat[3] = (float)vmax;
        feat[4] = q10; feat[5] = q25; feat[6] = q50; feat[7] = q75; feat[8] = q90;
        feat[9] = m1; feat[10] = s1; feat[11] = d1_max; feat[12] = d1_min; feat[13] = max_abs_d1;
        feat[14] = m2d; feat[15] = s2; feat[16] = d2_max_abs;
        feat[17] = zcr; feat[18] = ac1; feat[19] = ac2; feat[20] = cs_max;
        feat[21] = skew; feat[22] = kurt;

        /* ---- Normalize ---- */
        for (int f = 0; f < n_feat; f++) {
            feat[f] = (feat[f] - feat_mean[f]) * feat_inv_std[f];
        }

        /* ---- MLP forward: 23 -> 64 (ReLU) -> 2 ---- */
        for (int h = 0; h < n_hidden; h++) {
            float acc = b1[h];
            for (int f = 0; f < n_feat; f++) {
                acc += feat[f] * W1[(long)f * n_hidden + h];
            }
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }
        for (int c = 0; c < n_classes; c++) {
            float acc = b2[c];
            for (int h = 0; h < n_hidden; h++) {
                acc += hidden[h] * W2[(long)h * n_classes + c];
            }
            logits[c] = acc;
        }

        /* ---- Argmax ---- */
        out_byte = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```