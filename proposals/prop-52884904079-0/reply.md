```hypothesis
Family: label-tsfeat (time-series features + small MLP). Anomalies are temporal patterns (spikes, level shifts, frequency changes) that manifest in global statistics (differences, autocorrelation, zero-crossings) rather than per-position values. A 16-feature extractor + 32-unit ReLU MLP captures these structure while keeping inference cheap (16 features + 2 matrix multiplies). If dev accuracy doesn't beat label-linear, the features are insufficient or the MLP overfits the small training set.
```
```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters (tuned on paper; deterministic)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
H = 32  # hidden units
N_FEAT = 16

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def bytes_to_float(arr):
    # quantized: (x+4)/8*255 -> x = byte/255*8 - 4
    return (arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def extract_features(X_bytes):
    # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    feats = np.zeros((n, N_FEAT), dtype=np.float32)
    for i in range(n):
        x = bytes_to_float(X_bytes[i])
        # 1-4: basic stats
        feats[i,0] = x.mean()
        feats[i,1] = x.std()
        feats[i,2] = x.min()
        feats[i,3] = x.max()
        # first diff
        d1 = x[1:] - x[:-1]  # 63
        feats[i,4] = d1.mean()
        feats[i,5] = d1.std()
        feats[i,6] = d1.max()
        feats[i,7] = d1.min()
        feats[i,8] = np.abs(d1).max()
        # second diff
        d2 = d1[1:] - d1[:-1]  # 62
        feats[i,9] = d2.std()
        feats[i,10] = np.abs(d2).max()
        # zero crossing rate of d1
        zc = ((d1[:-1] * d1[1:]) < 0).sum()
        feats[i,11] = zc / 62.0
        # autocorr lag 1,2,3
        xc = x - x.mean()
        var = xc.var() + 1e-8
        for lag, idx in [(1,12), (2,13), (3,14)]:
            feats[i,idx] = (xc[:-lag] * xc[lag:]).mean() / var
        # energy ratio
        feats[i,15] = (d1**2).sum() / (x**2).sum()
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert X_bytes.shape[1] == 64

    # Feature extraction
    Z = extract_features(X_bytes)
    # Standardize features on training set
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd
    n, k = Z.shape
    assert k == N_FEAT

    # Split last 20% for tuning (not used for final training, but we could)
    # For now train on all data
    rng = np.random.default_rng(SEED)
    # MLP: Z (n,k) -> ReLU(Z@W1+b1) -> h (n,H) -> h@W2+b2 -> logits (n,C)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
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
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # softmax grad
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # backprop
            gh = g @ W2.T
            gh *= (a > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights: magic, n_feat, H, C, mu[k], sd[k], W1[k*H], b1[H], W2[H*C], b2[C]
    magic = 0x4C545346  # 'LTSF'
    out = struct.pack("<4i", magic, N_FEAT, H, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x4C545346) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], H = hd[2], C = hd[3];
    if (n_feat != 16 || C != 2 || H != 32) { fprintf(stderr, "unexpected dims\n"); return 3; }
    const float *ptr = (const float *)(hd + 4);
    const float *mu = ptr; ptr += n_feat;
    const float *sd = ptr; ptr += n_feat;
    const float *W1 = ptr; ptr += n_feat * H;
    const float *b1 = ptr; ptr += H;
    const float *W2 = ptr; ptr += H * C;
    const float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * n_feat);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert bytes to float: (byte/255)*8 - 4
        float xs[64];
        for (int j = 0; j < 64; j++) xs[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        // Feature extraction (matching Python)
        float sum = 0, sum2 = 0, minv = xs[0], maxv = xs[0];
        for (int j = 0; j < 64; j++) {
            float v = xs[j];
            sum += v; sum2 += v*v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean = sum / 64.0f;
        float variance = sum2 / 64.0f - mean * mean;
        float std = sqrtf(variance > 0 ? variance : 1e-8f);

        float d1[63];
        for (int j = 0; j < 63; j++) d1[j] = xs[j+1] - xs[j];
        float d1_sum = 0, d1_sum2 = 0, d1_max = d1[0], d1_min = d1[0], d1_maxabs = fabsf(d1[0]);
        for (int j = 0; j < 63; j++) {
            float v = d1[j];
            d1_sum += v; d1_sum2 += v*v;
            if (v > d1_max) d1_max = v;
            if (v < d1_min) d1_min = v;
            float av = fabsf(v);
            if (av > d1_maxabs) d1_maxabs = av;
        }
        float d1_mean = d1_sum / 63.0f;
        float d1_var = d1_sum2 / 63.0f - d1_mean * d1_mean;
        float d1_std = sqrtf(d1_var > 0 ? d1_var : 1e-8f);

        float d2[62];
        for (int j = 0; j < 62; j++) d2[j] = d1[j+1] - d1[j];
        float d2_sum2 = 0, d2_maxabs = fabsf(d2[0]);
        for (int j = 0; j < 62; j++) {
            float v = d2[j];
            d2_sum2 += v*v;
            float av = fabsf(v);
            if (av > d2_maxabs) d2_maxabs = av;
        }
        float d2_std = sqrtf(d2_sum2 / 62.0f);

        // zero crossing rate of d1
        int zc = 0;
        for (int j = 0; j < 62; j++) if (d1[j] * d1[j+1] < 0) zc++;
        float zcr = zc / 62.0f;

        // autocorr lag 1,2,3
        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = xs[j] - mean;
        float ac[3] = {0};
        for (int lag = 1; lag <= 3; lag++) {
            float num = 0;
            for (int j = 0; j < 64 - lag; j++) num += xc[j] * xc[j+lag];
            ac[lag-1] = num / (variance * (64 - lag));
        }

        // energy ratio
        float d1_energy = 0, x_energy = 0;
        for (int j = 0; j < 63; j++) d1_energy += d1[j] * d1[j];
        for (int j = 0; j < 64; j++) x_energy += xs[j] * xs[j];
        float energy_ratio = (x_energy > 0) ? d1_energy / x_energy : 0;

        // Assemble raw features
        float raw[16] = {
            mean, std, minv, maxv,
            d1_mean, d1_std, d1_max, d1_min, d1_maxabs,
            d2_std, d2_maxabs,
            zcr,
            ac[0], ac[1], ac[2],
            energy_ratio
        };

        // Standardize
        for (int j = 0; j < n_feat; j++) feat[j] = (raw[j] - mu[j]) / sd[j];

        // Hidden layer: ReLU(feat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int j = 0; j < n_feat; j++) acc += feat[j] * W1[j * H + h];
            hidden[h] = acc > 0 ? acc : 0;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[h * C + c];
            logits[c] = acc;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```