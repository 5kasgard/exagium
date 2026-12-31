```hypothesis
Family: anomfeat (anomaly-specific features + small MLP). The 64-sample windows are quantized noisy sinusoids; anomalies are spikes, level shifts, or frequency changes. Handcrafted features (mean, std, differences, autocorrelations, zero-crossings, spike counts) capture these patterns better than raw bytes. A 16-unit ReLU MLP on 16 normalized features adds non-linearity while staying extremely fast (≈2000 instructions/item). If dev accuracy ≤0.97 or instructions >5000, the feature set is insufficient or too costly.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
H = 16          # hidden units
F = 16          # number of features

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, F) float32"""
    n = X_bytes.shape[0]
    x = (X_bytes.astype(np.float32) / 255.0 * 8.0 - 4.0)  # map to approx [-4,4]
    feats = np.zeros((n, F), dtype=np.float32)
    # 0: mean
    feats[:, 0] = x.mean(axis=1)
    # 1: std
    feats[:, 1] = x.std(axis=1)
    # 2: max
    feats[:, 2] = x.max(axis=1)
    # 3: min
    feats[:, 3] = x.min(axis=1)
    # 4: max abs first diff
    diff1 = np.abs(np.diff(x, axis=1))
    feats[:, 4] = diff1.max(axis=1)
    # 5: max abs second diff
    diff2 = np.abs(x[:, 2:] - 2*x[:, 1:-1] + x[:, :-2])
    feats[:, 5] = diff2.max(axis=1)
    # 6: mean first half - mean second half
    feats[:, 6] = x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1)
    # 7: std first half - std second half
    feats[:, 7] = x[:, :32].std(axis=1) - x[:, 32:].std(axis=1)
    # 8,9,10: autocorrelation at lag 1,2,3
    for lag, col in [(1,8), (2,9), (3,10)]:
        num = (x[:, :-lag] * x[:, lag:]).sum(axis=1)
        den = (x * x).sum(axis=1)
        feats[:, col] = np.where(den > 0, num / den, 0.0)
    # 11: zero-crossing rate of centered signal
    centered = x - feats[:, 0:1]
    signs = np.sign(centered)
    zc = ((signs[:, 1:] * signs[:, :-1]) < 0).sum(axis=1).astype(np.float32)
    feats[:, 11] = zc / 63.0
    # 12: count > mean + 3*std
    # 13: count < mean - 3*std
    upper = feats[:, 0:1] + 3 * feats[:, 1:2]
    lower = feats[:, 0:1] - 3 * feats[:, 1:2]
    feats[:, 12] = (x > upper).sum(axis=1).astype(np.float32)
    feats[:, 13] = (x < lower).sum(axis=1).astype(np.float32)
    # 14: max absolute value
    feats[:, 14] = np.maximum(np.abs(feats[:, 2]), np.abs(feats[:, 3]))
    # 15: mean absolute value
    feats[:, 15] = np.abs(x).mean(axis=1)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # Feature extraction
    Z = compute_features(X_bytes)  # (n, F)

    # Normalize features using training statistics
    feat_mean = Z.mean(axis=0).astype(np.float32)
    feat_std = Z.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = (Z - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    # Initialize MLP
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            # backward
            gh = g @ W2.T
            gh *= (a > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(axis=0),
                h.T @ g + L2 * W2,
                g.sum(axis=0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic: 0x464F4E41 ('ANOF' little-endian)
    # Layout: magic, F, H, C, feat_mean[F], feat_std[F], W1[F*H], b1[H], W2[H*C], b2[C]
    out = struct.pack("<4i", 0x464F4E41, F, H, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* anomfeat inference: ./infer weights.bin in.rec N */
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, (k>>8)&255, (k>>16)&255, (k>>24)&255};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x464F4E41) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 16 || H != 16 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16 + 4L*(F + F + F*H + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *feat_mean = p; p += F;
    const float *feat_std  = p; p += F;
    const float *W1 = p; p += F*H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += H*C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *features = malloc(F * sizeof(float));
    float *hidden   = malloc(H * sizeof(float));
    float *logits   = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* Convert bytes to float in [-4,4] */
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = xi[j] / 255.0f * 8.0f - 4.0f;

        /* Feature computation (must match train.py exactly) */
        float mean = 0, m2 = 0, maxv = -1e9, minv = 1e9;
        for (int j = 0; j < 64; j++) {
            float v = xf[j];
            mean += v;
            m2 += v*v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        mean /= 64.0f;
        float std = sqrtf(fmaxf(0.0f, m2/64.0f - mean*mean));

        float max_diff1 = 0;
        for (int j = 0; j < 63; j++) {
            float d = fabsf(xf[j+1] - xf[j]);
            if (d > max_diff1) max_diff1 = d;
        }
        float max_diff2 = 0;
        for (int j = 0; j < 62; j++) {
            float d = fabsf(xf[j+2] - 2*xf[j+1] + xf[j]);
            if (d > max_diff2) max_diff2 = d;
        }
        float mean1 = 0, mean2 = 0, m2_1 = 0, m2_2 = 0;
        for (int j = 0; j < 32; j++) { mean1 += xf[j]; m2_1 += xf[j]*xf[j]; }
        for (int j = 32; j < 64; j++) { mean2 += xf[j]; m2_2 += xf[j]*xf[j]; }
        mean1 /= 32.0f; mean2 /= 32.0f;
        float std1 = sqrtf(fmaxf(0.0f, m2_1/32.0f - mean1*mean1));
        float std2 = sqrtf(fmaxf(0.0f, m2_2/32.0f - mean2*mean2));

        float ac_num[3] = {0}, ac_den = 0;
        for (int j = 0; j < 64; j++) ac_den += xf[j]*xf[j];
        for (int lag = 1; lag <= 3; lag++) {
            for (int j = 0; j < 64-lag; j++) ac_num[lag-1] += xf[j]*xf[j+lag];
        }
        float ac1 = (ac_den > 0) ? ac_num[0]/ac_den : 0;
        float ac2 = (ac_den > 0) ? ac_num[1]/ac_den : 0;
        float ac3 = (ac_den > 0) ? ac_num[2]/ac_den : 0;

        float zc = 0;
        float prev_sign = (xf[0] > mean) ? 1 : (xf[0] < mean ? -1 : 0);
        for (int j = 1; j < 64; j++) {
            float cur_sign = (xf[j] > mean) ? 1 : (xf[j] < mean ? -1 : 0);
            if (prev_sign * cur_sign < 0) zc += 1;
            prev_sign = cur_sign;
        }
        zc /= 63.0f;

        float upper = mean + 3*std;
        float lower = mean - 3*std;
        float spike_up = 0, spike_down = 0;
        for (int j = 0; j < 64; j++) {
            if (xf[j] > upper) spike_up++;
            if (xf[j] < lower) spike_down++;
        }
        float max_abs = fmaxf(fabsf(maxv), fabsf(minv));
        float mean_abs = 0;
        for (int j = 0; j < 64; j++) mean_abs += fabsf(xf[j]);
        mean_abs /= 64.0f;

        features[0] = mean; features[1] = std; features[2] = maxv; features[3] = minv;
        features[4] = max_diff1; features[5] = max_diff2;
        features[6] = mean1 - mean2; features[7] = std1 - std2;
        features[8] = ac1; features[9] = ac2; features[10] = ac3;
        features[11] = zc; features[12] = spike_up; features[13] = spike_down;
        features[14] = max_abs; features[15] = mean_abs;

        /* Normalize */
        for (int f = 0; f < F; f++) features[f] = (features[f] - feat_mean[f]) / feat_std[f];

        /* MLP forward */
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int f = 0; f < F; f++) sum += features[f] * W1[f*H + h];
            hidden[h] = sum > 0 ? sum : 0;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[h*C + c];
            logits[c] = sum;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```