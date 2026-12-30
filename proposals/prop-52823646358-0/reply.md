```hypothesis
Family: anomfeat2 (hand-crafted anomaly features + tiny MLP). The 64-sample windows are quantized noisy sinusoids; anomalies are spikes, level shifts, or frequency changes. Sixteen statistical/time-series features (moments, differences, autocorrelations) capture these distortions efficiently. A 16→16→2 MLP on z-scored features should exceed 0.988 accuracy at ~5k instructions/item. Failure mode: if features are insufficiently discriminative, accuracy stalls near 0.98 (like anofeat/anomfeat).
```
```python
import json, math, struct, sys
import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F46  # 'ANOF'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8 -> (n, 16) float32
    n = X.shape[0]
    f = X.astype(np.float32)
    df = f[:, 1:] - f[:, :-1]           # (n, 63)
    ddf = df[:, 1:] - df[:, :-1]        # (n, 62)
    feats = np.empty((n, 16), np.float32)
    feats[:, 0] = f.mean(axis=1)
    feats[:, 1] = f.std(axis=1)
    feats[:, 2] = f.max(axis=1)
    feats[:, 3] = f.min(axis=1)
    feats[:, 4] = df.mean(axis=1)
    feats[:, 5] = df.std(axis=1)
    feats[:, 6] = np.abs(df).max(axis=1)
    feats[:, 7] = np.abs(df).mean(axis=1)
    feats[:, 8] = ddf.max(axis=1)
    feats[:, 9] = ddf.min(axis=1)
    feats[:, 10] = ddf.std(axis=1)
    # autocorr lag 1, 2
    fz = f - feats[:, 0:1]
    var = (fz * fz).sum(axis=1) + 1e-8
    feats[:, 11] = (fz[:, :-1] * fz[:, 1:]).sum(axis=1) / var
    feats[:, 12] = (fz[:, :-2] * fz[:, 2:]).sum(axis=1) / var
    feats[:, 13] = (ddf * ddf).mean(axis=1)
    # skew, kurtosis
    std = feats[:, 1:2] + 1e-8
    m3 = ((fz / std) ** 3).mean(axis=1)
    m4 = ((fz / std) ** 4).mean(axis=1)
    feats[:, 14] = m3
    feats[:, 15] = m4 - 3.0
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = 16
    rng = np.random.default_rng(SEED)
    Z = extract_features(X)
    # z-score features on training set
    f_mean = Z.mean(axis=0).astype(np.float32)
    f_std = Z.std(axis=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    Z = ((Z - f_mean) / f_std).astype(np.float32)
    n, _ = Z.shape
    # init MLP
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0, dtype=np.float32)
            logits = h @ W2 + b2
            # softmax + grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[a <= 0] = 0.0
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # pack weights: magic, F, H, C, f_mean[F], f_std[F], W1[F*H], b1[H], W2[H*C], b2[C]
    out = struct.pack("<4i", MAGIC, F, H, C)
    out += f_mean.tobytes() + f_std.tobytes()
    out += W1.tobytes() + b1.tobytes() + W2.tobytes() + b2.tobytes()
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

static void extract_features(const unsigned char *x, float *feat, const float *f_mean, const float *f_std) {
    float f[64];
    for (int i = 0; i < 64; i++) f[i] = (float)x[i];
    float df[63], ddf[62];
    for (int i = 0; i < 63; i++) df[i] = f[i+1] - f[i];
    for (int i = 0; i < 62; i++) ddf[i] = df[i+1] - df[i];
    // 0: mean, 1: std, 2: max, 3: min
    float sum = 0, sum2 = 0, mx = f[0], mn = f[0];
    for (int i = 0; i < 64; i++) { sum += f[i]; sum2 += f[i]*f[i]; if (f[i] > mx) mx = f[i]; if (f[i] < mn) mn = f[i]; }
    float mean = sum / 64.0f;
    float var = sum2 / 64.0f - mean*mean; if (var < 0) var = 0;
    feat[0] = mean; feat[1] = sqrtf(var); feat[2] = mx; feat[3] = mn;
    // 4: mean_df, 5: std_df, 6: max_abs_df, 7: mean_abs_df
    sum = 0; sum2 = 0; mx = df[0]; mn = df[0]; float max_abs = fabsf(df[0]), mean_abs = fabsf(df[0]);
    for (int i = 0; i < 63; i++) { sum += df[i]; sum2 += df[i]*df[i]; if (df[i] > mx) mx = df[i]; if (df[i] < mn) mn = df[i]; float a = fabsf(df[i]); if (a > max_abs) max_abs = a; mean_abs += a; }
    feat[4] = sum / 63.0f;
    var = sum2 / 63.0f - feat[4]*feat[4]; if (var < 0) var = 0;
    feat[5] = sqrtf(var); feat[6] = max_abs; feat[7] = mean_abs / 63.0f;
    // 8: max_ddf, 9: min_ddf, 10: std_ddf
    mx = ddf[0]; mn = ddf[0]; sum = 0; sum2 = 0;
    for (int i = 0; i < 62; i++) { sum += ddf[i]; sum2 += ddf[i]*ddf[i]; if (ddf[i] > mx) mx = ddf[i]; if (ddf[i] < mn) mn = ddf[i]; }
    feat[8] = mx; feat[9] = mn;
    var = sum2 / 62.0f - (sum/62.0f)*(sum/62.0f); if (var < 0) var = 0;
    feat[10] = sqrtf(var);
    // 11: acf1, 12: acf2
    float fz[64];
    for (int i = 0; i < 64; i++) fz[i] = f[i] - mean;
    float var_f = 0; for (int i = 0; i < 64; i++) var_f += fz[i]*fz[i]; var_f += 1e-8f;
    float acf1 = 0, acf2 = 0;
    for (int i = 0; i < 63; i++) acf1 += fz[i]*fz[i+1];
    for (int i = 0; i < 62; i++) acf2 += fz[i]*fz[i+2];
    feat[11] = acf1 / var_f; feat[12] = acf2 / var_f;
    // 13: energy_ddf
    float e = 0; for (int i = 0; i < 62; i++) e += ddf[i]*ddf[i]; feat[13] = e / 62.0f;
    // 14: skew, 15: kurtosis (excess)
    float m3 = 0, m4 = 0;
    float std_f = feat[1] + 1e-8f;
    for (int i = 0; i < 64; i++) { float z = fz[i] / std_f; m3 += z*z*z; m4 += z*z*z*z; }
    feat[14] = m3 / 64.0f; feat[15] = m4 / 64.0f - 3.0f;
    // z-score
    for (int i = 0; i < 16; i++) feat[i] = (feat[i] - f_mean[i]) / f_std[i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 16 || H != 16 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 16 + (size_t)F*4*2 + (size_t)F*H*4 + H*4 + (size_t)H*C*4 + C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }
    float *ptr = (float *)(hd + 4);
    float *f_mean = ptr; ptr += F;
    float *f_std = ptr; ptr += F;
    float *W1 = ptr; ptr += F * H;
    float *b1 = ptr; ptr += H;
    float *W2 = ptr; ptr += H * C;
    float *b2 = ptr;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], hidden[16], scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        extract_features(xi, feat, f_mean, f_std);
        // hidden = ReLU(feat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int f = 0; f < F; f++) acc += feat[f] * W1[f * H + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }
        // scores = hidden @ W2 + b2
        scores[0] = b2[0]; scores[1] = b2[1];
        for (int h = 0; h < H; h++) {
            float hv = hidden[h];
            scores[0] += hv * W2[h * C + 0];
            scores[1] += hv * W2[h * C + 1];
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```