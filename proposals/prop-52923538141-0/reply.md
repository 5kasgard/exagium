```hypothesis
tsfeat: discretized linear model on 208 engineered time-series features (raw bytes, 1st/2nd differences, autocorr lags 1–8, 4 local means/stds, zero-crossing rate, global mean/std). Targets the three anomaly types explicitly: spikes → large 2nd diff; level shifts → local mean change; frequency changes → autocorr/zero-crossing shift. Beats label-linear by capturing temporal structure while staying fast via lookup tables; fails if quantization loses discriminative info or features don't generalize.
```
```python
import json, math, os, struct, sys

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")

H = 0
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X_raw):
    """X_raw: (n, 64) uint8. Returns (n, 208) uint8 features."""
    n = X_raw.shape[0]
    feats = []

    # 1. Raw bytes: 64
    feats.append(X_raw)

    # 2. First differences: 63, clipped to [-128,127] + 128
    diff1 = X_raw[:, 1:].astype(np.int16) - X_raw[:, :-1].astype(np.int16)
    diff1 = np.clip(diff1, -128, 127) + 128
    feats.append(diff1.astype(np.uint8))

    # 3. Second differences: 62, clipped to [-128,127] + 128
    diff2 = (X_raw[:, 2:].astype(np.int16)
             - 2 * X_raw[:, 1:-1].astype(np.int16)
             + X_raw[:, :-2].astype(np.int16))
    diff2 = np.clip(diff2, -128, 127) + 128
    feats.append(diff2.astype(np.uint8))

    # 4. Autocorrelation lags 1..8: 8 features, quantized (ac+1)*127.5
    Xf = X_raw.astype(np.float32)
    Xf_c = Xf - Xf.mean(axis=1, keepdims=True)
    norms = (Xf_c ** 2).sum(axis=1) + 1e-6
    ac_list = []
    for lag in range(1, 9):
        if lag < 64:
            ac = (Xf_c[:, :-lag] * Xf_c[:, lag:]).sum(axis=1) / norms
        else:
            ac = np.zeros(n, np.float32)
        ac_q = np.clip(np.round((ac + 1.0) * 127.5), 0, 255).astype(np.uint8)
        ac_list.append(ac_q[:, None])
    feats.append(np.hstack(ac_list))

    # 5. Local means (4 windows of 16): 4 features, rounded
    lm_list = []
    for w in range(4):
        s, e = w * 16, w * 16 + 16
        m = np.round(X_raw[:, s:e].mean(axis=1)).astype(np.uint8)
        lm_list.append(m[:, None])
    feats.append(np.hstack(lm_list))

    # 6. Local stds (4 windows of 16): 4 features, rounded
    ls_list = []
    for w in range(4):
        s, e = w * 16, w * 16 + 16
        window = X_raw[:, s:e].astype(np.float32)
        mean = window.mean(axis=1)
        var = (window ** 2).mean(axis=1) - mean ** 2
        var = np.maximum(var, 0)
        std = np.sqrt(var)
        ls_list.append(np.clip(np.round(std), 0, 255).astype(np.uint8)[:, None])
    feats.append(np.hstack(ls_list))

    # 7. Zero-crossing rate (crossings of 128): 1 feature
    zc = ((X_raw[:, :-1] < 128) != (X_raw[:, 1:] < 128)).sum(axis=1).astype(np.uint8)
    feats.append(zc[:, None])

    # 8. Global mean: 1 feature, rounded
    gm = np.round(X_raw.mean(axis=1)).astype(np.uint8)
    feats.append(gm[:, None])

    # 9. Global std: 1 feature, rounded
    gs = X_raw.astype(np.float32).std(axis=1)
    gs_q = np.clip(np.round(gs), 0, 255).astype(np.uint8)
    feats.append(gs_q[:, None])

    return np.hstack(feats)


def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    X = compute_features(X_raw)
    n, d = X.shape
    print(f"tsfeat: n={n}, d={d}", file=sys.stderr)

    rng = np.random.default_rng(SEED)
    # Weight matrix: (d*256, C) -> reshaped to (d, 256, C)
    W1 = np.zeros((d * 256, C), np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # Logits = sum_j W1[j*256:(j+1)*256, :][xb[:, j]] + b1
            logits = np.tile(b1, (len(yb), 1))
            for j in range(d):
                logits += W1[j * 256:(j + 1) * 256][xb[:, j]]
            g = softmax_grad(logits, yb)

            grad_W1 = np.zeros_like(W1)
            for j in range(d):
                np.add.at(grad_W1[j * 256:(j + 1) * 256], xb[:, j], g)
            grad_W1 += L2 * W1
            grad_b1 = g.sum(axis=0)

            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W1, grad_b1])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export: magic, d, H, C, T[d,256,C], b1[C]
    T = W1.reshape(d, 256, C).astype(np.float32)
    out = (struct.pack("<4i", 0x54424C31, d, H, C)
           + T.astype("<f4").tobytes()
           + b1.astype("<f4").tobytes())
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || d != 208 || H != 0 ||
        nw != 16 + 4L * ((long)d * 256 * W + W)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * W;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    unsigned char features[208];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        int fi = 0;
        // 1. Raw bytes (64)
        for (int j = 0; j < 64; j++) features[fi++] = xi[j];

        // 2. First differences (63)
        for (int j = 0; j < 63; j++) {
            int diff = xi[j + 1] - xi[j];
            if (diff < -128) diff = -128;
            else if (diff > 127) diff = 127;
            features[fi++] = diff + 128;
        }

        // 3. Second differences (62)
        for (int j = 0; j < 62; j++) {
            int diff = xi[j + 2] - 2 * xi[j + 1] + xi[j];
            if (diff < -128) diff = -128;
            else if (diff > 127) diff = 127;
            features[fi++] = diff + 128;
        }

        // 4. Autocorrelation lags 1..8 (8)
        float xf[64];
        float mean = 0.0f;
        for (int j = 0; j < 64; j++) mean += xi[j];
        mean /= 64.0f;
        float norm = 0.0f;
        for (int j = 0; j < 64; j++) {
            xf[j] = xi[j] - mean;
            norm += xf[j] * xf[j];
        }
        if (norm < 1e-6f) norm = 1e-6f;
        for (int lag = 1; lag <= 8; lag++) {
            float ac = 0.0f;
            for (int j = 0; j < 64 - lag; j++) ac += xf[j] * xf[j + lag];
            ac /= norm;
            int ac_q = (int)((ac + 1.0f) * 127.5f);
            if (ac_q < 0) ac_q = 0;
            else if (ac_q > 255) ac_q = 255;
            features[fi++] = ac_q;
        }

        // 5. Local means (4 windows of 16)
        for (int w = 0; w < 4; w++) {
            int start = w * 16;
            float sum = 0.0f;
            for (int j = 0; j < 16; j++) sum += xi[start + j];
            features[fi++] = (int)(sum / 16.0f + 0.5f);
        }

        // 6. Local stds (4 windows of 16)
        for (int w = 0; w < 4; w++) {
            int start = w * 16;
            float sum = 0.0f, sum2 = 0.0f;
            for (int j = 0; j < 16; j++) {
                float v = xi[start + j];
                sum += v; sum2 += v * v;
            }
            float m = sum / 16.0f;
            float var = sum2 / 16.0f - m * m;
            if (var < 0) var = 0;
            float std = sqrtf(var);
            int std_q = (int)(std + 0.5f);
            if (std_q > 255) std_q = 255;
            features[fi++] = std_q;
        }

        // 7. Zero-crossing rate (1)
        int zc = 0;
        for (int j = 0; j < 63; j++) {
            int a = xi[j] < 128;
            int b = xi[j + 1] < 128;
            if (a != b) zc++;
        }
        features[fi++] = zc;

        // 8. Global mean (1)
        float gsum = 0.0f;
        for (int j = 0; j < 64; j++) gsum += xi[j];
        features[fi++] = (int)(gsum / 64.0f + 0.5f);

        // 9. Global std (1)
        float gsum2 = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            gsum2 += v * v;
        }
        float gmean = gsum / 64.0f;
        float gvar = gsum2 / 64.0f - gmean * gmean;
        if (gvar < 0) gvar = 0;
        float gstd = sqrtf(gvar);
        int gstd_q = (int)(gstd + 0.5f);
        if (gstd_q > 255) gstd_q = 255;
        features[fi++] = gstd_q;

        // Accumulate logits
        for (int c = 0; c < C; c++) acc[c] = b1[c];
        for (int j = 0; j < d; j++) {
            int v = features[j];
            const float *t = T + ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```