```hypothesis
Family: label-featmlp — 12 hand-crafted time-domain features (mean, variance, max/mean adjacent diff, max deviation, autocorr at lags 1/2/4/8, zero-crossing rate, tail proportions beyond 2σ) fed to a 1-hidden-layer ReLU MLP (12→16→2). Anomalies (spike, level shift, frequency change) manifest strongly in these statistics; the MLP learns their non-linear combinations. With ~1k weights it is far smaller than label-linear's per-byte tables (64×256×W) and inference is O(64) feature extraction + tiny MLP. Failure: dev accuracy does not beat label-linear by >1%.
```
```python
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
FEAT_DIM = 12
MAGIC = 0x46454154  # "FEAT"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, FEAT_DIM), dtype=np.float32)
    x = X.astype(np.float64)
    mean = x.mean(axis=1)
    var = x.var(axis=1)
    std = np.sqrt(var + 1e-8)
    f[:,0] = mean
    f[:,1] = var
    diff = np.abs(x[:,1:] - x[:,:-1])
    f[:,2] = diff.max(axis=1)
    f[:,3] = diff.mean(axis=1)
    dev = np.abs(x - mean[:,None])
    f[:,4] = dev.max(axis=1)
    xc = x - mean[:,None]
    for lag, col in [(1,5), (2,6), (4,7), (8,8)]:
        if lag < 64:
            num = (xc[:,:-lag] * xc[:,lag:]).sum(axis=1)
            den = (xc**2).sum(axis=1) + 1e-8
            f[:,col] = num / den
        else:
            f[:,col] = 0
    zc = ((xc[:,:-1] * xc[:,1:]) < 0).sum(axis=1) / 63.0
    f[:,9] = zc
    upper = mean + 2*std
    lower = mean - 2*std
    f[:,10] = (x > upper[:,None]).mean(axis=1)
    f[:,11] = (x < lower[:,None]).mean(axis=1)
    return f.astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    X = extract_features(X_bytes)
    n, k = X.shape
    assert k == FEAT_DIM
    rng = np.random.default_rng(SEED)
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
            z, yy = X[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = g @ W2.T
            gh[a <= 0] = 0
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    out = struct.pack("<5i", MAGIC, 64, H, C, FEAT_DIM)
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
    if (nw < 20 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], F = hd[4];
    if (d != 64 || C != 2 || F != 12 || H <= 0 || H > 256) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long expected = 20 + 4L * (F * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W1 = (const float *)(hd + 5);
    const float *b1 = W1 + F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12];
    float *hidden = malloc(sizeof(float) * H);
    float logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];
        float mean = 0.0f;
        for (int j = 0; j < 64; j++) mean += xf[j];
        mean /= 64.0f;
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; var += d * d; }
        var /= 64.0f;
        float std = sqrtf(var + 1e-8f);
        feat[0] = mean;
        feat[1] = var;
        float max_adj = 0.0f, sum_adj = 0.0f;
        for (int j = 1; j < 64; j++) {
            float d = fabsf(xf[j] - xf[j-1]);
            if (d > max_adj) max_adj = d;
            sum_adj += d;
        }
        feat[2] = max_adj;
        feat[3] = sum_adj / 63.0f;
        float max_dev = 0.0f;
        for (int j = 0; j < 64; j++) {
            float d = fabsf(xf[j] - mean);
            if (d > max_dev) max_dev = d;
        }
        feat[4] = max_dev;
        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = xf[j] - mean;
        float denom = 0.0f;
        for (int j = 0; j < 64; j++) denom += xc[j] * xc[j];
        denom += 1e-8f;
        int lags[4] = {1,2,4,8};
        for (int li = 0; li < 4; li++) {
            int lag = lags[li];
            float num = 0.0f;
            for (int j = 0; j < 64 - lag; j++) num += xc[j] * xc[j + lag];
            feat[5 + li] = num / denom;
        }
        int zc = 0;
        for (int j = 0; j < 63; j++) if (xc[j] * xc[j+1] < 0.0f) zc++;
        feat[9] = (float)zc / 63.0f;
        float upper = mean + 2.0f * std;
        float lower = mean - 2.0f * std;
        int cnt_up = 0, cnt_low = 0;
        for (int j = 0; j < 64; j++) {
            if (xf[j] > upper) cnt_up++;
            if (xf[j] < lower) cnt_low++;
        }
        feat[10] = (float)cnt_up / 64.0f;
        feat[11] = (float)cnt_low / 64.0f;
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int f = 0; f < F; f++) sum += feat[f] * W1[f * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```