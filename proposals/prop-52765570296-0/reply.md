```hypothesis
The anomaly task involves 64-sample windows with three anomaly types: spikes, level shifts, and frequency changes. A linear model on raw bytes cannot easily capture these temporal patterns. Hand-crafted statistical features (mean, variance, min, max, max/mean absolute first difference, zero crossings of first difference, autocorrelation at lags 1 and 2, energy of second differences) are highly informative for these anomalies and can be computed in a single pass. A logistic regression on these 10 normalized features will be extremely fast (microseconds per item) and should surpass the raw linear baseline by a large margin, while remaining far cheaper than convolutional or MLP approaches. If dev accuracy does not exceed label-linear by at least 0.5%, the feature set is insufficient and a learned feature extractor would be needed.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
NUM_FEAT = 10
MAGIC = 0x414E4F4D  # 'MONA' in little-endian bytes

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(x):  # x: (N, 64) uint8
    xf = x.astype(np.float32)
    N = xf.shape[0]
    feats = np.zeros((N, NUM_FEAT), np.float32)
    # 1: mean
    feats[:, 0] = xf.mean(axis=1)
    # 2: std
    feats[:, 1] = xf.std(axis=1)
    # 3: min
    feats[:, 2] = xf.min(axis=1)
    # 4: max
    feats[:, 3] = xf.max(axis=1)
    # first differences
    diff1 = xf[:, 1:] - xf[:, :-1]  # (N, 63)
    abs_diff1 = np.abs(diff1)
    # 5: max absolute first difference
    feats[:, 4] = abs_diff1.max(axis=1)
    # 6: mean absolute first difference
    feats[:, 5] = abs_diff1.mean(axis=1)
    # 7: zero crossings of first difference (sign changes)
    sign = np.sign(diff1)
    # avoid zero: treat zero as positive? but diff1 rarely exactly zero. Use sign != 0
    zc = (sign[:, 1:] * sign[:, :-1] < 0).sum(axis=1)
    feats[:, 6] = zc.astype(np.float32)
    # 8: autocorrelation lag 1
    # normalize by variance
    xc = xf - feats[:, 0:1]
    var = feats[:, 1:2] ** 2 + 1e-8
    ac1 = (xc[:, :-1] * xc[:, 1:]).sum(axis=1) / (var[:, 0] * 63)
    feats[:, 7] = ac1
    # 9: autocorrelation lag 2
    ac2 = (xc[:, :-2] * xc[:, 2:]).sum(axis=1) / (var[:, 0] * 62)
    feats[:, 8] = ac2
    # 10: energy of second differences
    diff2 = diff1[:, 1:] - diff1[:, :-1]  # (N, 62)
    feats[:, 9] = (diff2 * diff2).sum(axis=1)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # split last 20% for validation (tuning)
    n = X.shape[0]
    val_size = n // 5
    tr_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)

    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    # extract features
    F_tr = extract_features(X_tr)
    F_val = extract_features(X_val)

    # normalize features
    f_mean = F_tr.mean(axis=0).astype(np.float32)
    f_std = F_tr.std(axis=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    F_tr_n = (F_tr - f_mean) / f_std
    F_val_n = (F_val - f_mean) / f_std

    rng = np.random.default_rng(SEED)
    k = NUM_FEAT
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    best_val_acc = -1
    best_epoch = 0
    best_params = None
    t = 0

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / len(F_tr_n)))):
        order = rng.permutation(len(F_tr_n))
        for s in range(0, len(F_tr_n), BATCH):
            idx = order[s:s+BATCH]
            z, yy = F_tr_n[idx], y_tr[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

        # validation accuracy
        val_logits = F_val_n @ W + b
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [W.copy(), b.copy()]

    # retrain on all data for best_epoch+1 epochs
    W, b = best_params
    F_all = extract_features(X)
    F_all_n = (F_all - f_mean) / f_std
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in [W, b]]
    t = 0
    for epoch in range(best_epoch + 1):
        order = rng.permutation(len(F_all_n))
        for s in range(0, len(F_all_n), BATCH):
            idx = order[s:s+BATCH]
            z, yy = F_all_n[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip([W, b], grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights
    out = struct.pack("<4i", MAGIC, NUM_FEAT, C, 0)  # last 0 reserved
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 10 || C != 2) { fprintf(stderr, "bad feature/class count\n"); return 3; }
    long expected = 16 + (long)F * 4 * 2 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *f_mean = (const float *)(hd + 4);
    const float *f_std  = f_mean + F;
    const float *W      = f_std + F;
    const float *b      = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // 1: mean
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xf[j];
        float mean = sum / 64.0f;
        feat[0] = mean;

        // 2: std, 3: min, 4: max
        float var = 0.0f, minv = xf[0], maxv = xf[0];
        for (int j = 0; j < 64; j++) {
            float d = xf[j] - mean;
            var += d * d;
            if (xf[j] < minv) minv = xf[j];
            if (xf[j] > maxv) maxv = xf[j];
        }
        feat[1] = sqrtf(var / 64.0f);
        feat[2] = minv;
        feat[3] = maxv;

        // first differences
        float diff1[63];
        for (int j = 0; j < 63; j++) diff1[j] = xf[j+1] - xf[j];

        // 5: max absolute first difference
        float max_abs_diff1 = 0.0f;
        for (int j = 0; j < 63; j++) {
            float ad = fabsf(diff1[j]);
            if (ad > max_abs_diff1) max_abs_diff1 = ad;
        }
        feat[4] = max_abs_diff1;

        // 6: mean absolute first difference
        float mean_abs_diff1 = 0.0f;
        for (int j = 0; j < 63; j++) mean_abs_diff1 += fabsf(diff1[j]);
        feat[5] = mean_abs_diff1 / 63.0f;

        // 7: zero crossings of first difference
        int zc = 0;
        for (int j = 0; j < 62; j++) {
            float s1 = diff1[j];
            float s2 = diff1[j+1];
            if ((s1 > 0 && s2 < 0) || (s1 < 0 && s2 > 0)) zc++;
        }
        feat[6] = (float)zc;

        // 8: autocorrelation lag 1, 9: lag 2
        if (feat[1] > 1e-8f) {
            float var_scale = feat[1] * feat[1];
            float ac1 = 0.0f, ac2 = 0.0f;
            for (int j = 0; j < 63; j++) ac1 += (xf[j] - mean) * (xf[j+1] - mean);
            for (int j = 0; j < 62; j++) ac2 += (xf[j] - mean) * (xf[j+2] - mean);
            feat[7] = ac1 / (var_scale * 63.0f);
            feat[8] = ac2 / (var_scale * 62.0f);
        } else {
            feat[7] = 0.0f;
            feat[8] = 0.0f;
        }

        // 10: energy of second differences
        float energy_diff2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d2 = diff1[j+1] - diff1[j];
            energy_diff2 += d2 * d2;
        }
        feat[9] = energy_diff2;

        // normalize features
        for (int j = 0; j < 10; j++) {
            feat[j] = (feat[j] - f_mean[j]) / f_std[j];
        }

        // linear layer
        float logits[2] = {b[0], b[1]};
        for (int j = 0; j < 10; j++) {
            logits[0] += feat[j] * W[j * 2 + 0];
            logits[1] += feat[j] * W[j * 2 + 1];
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```