```hypothesis
Family: anomfeat2 – handcrafted statistical features (mean, std, max, min, 1st/2nd diff stats, spike counts, autocorr lags 1-3, zero-cross rate) fed to a tiny linear classifier (16→2). Why: the three anomaly types (spike, level shift, frequency change) are exactly what these 16 features capture; a linear model on them is far smaller (≈32 weights) and faster than the 64×256 lookup tables of label-linear, yet more expressive for this domain. Failure: if feature set misses subtle anomaly signatures, dev accuracy falls below label-linear (~0.97).
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F46  # "ANOF"
NFEAT = 16

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(bytes64):
    # bytes64: (64,) uint8, quantized (x+4)/8*255 -> x = (b/255)*8 - 4
    x = (bytes64.astype(np.float32) / 255.0) * 8.0 - 4.0   # (64,)
    mu = x.mean()
    sd = x.std() + 1e-6
    feat = np.empty(NFEAT, np.float32)
    feat[0] = mu
    feat[1] = sd
    feat[2] = x.max()
    feat[3] = x.min()
    d = x[1:] - x[:-1]                 # 63
    feat[4] = d.mean()
    feat[5] = d.std() + 1e-6
    feat[6] = d.max()
    feat[7] = d.min()
    feat[8] = np.sum(x > mu + 3*sd)
    feat[9] = np.sum(x < mu - 3*sd)
    # autocorr lags 1,2,3
    var = np.sum((x - mu)**2)
    for lag, idx in [(1,10),(2,11),(3,12)]:
        if var == 0:
            feat[idx] = 0.0
        else:
            feat[idx] = np.sum((x[:-lag]-mu)*(x[lag:]-mu)) / var
    # zero-cross rate of 1st diff
    zc = np.sum(d[:-1] * d[1:] < 0)
    feat[13] = zc / 62.0
    # 2nd diff stats
    dd = d[1:] - d[:-1]                # 62
    feat[14] = dd.mean()
    feat[15] = dd.std() + 1e-6
    return feat

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # feature matrix
    X = np.stack([extract_features(X_bytes[i]) for i in range(n)]).astype(np.float32)  # (n,16)
    # z-score features over training set (deterministic)
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-6
    X = (X - mu) / sd

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (NFEAT, C)) * math.sqrt(6.0 / NFEAT)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits = xb @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            g = (probs / len(yb)).astype(np.float32)
            grad_W = xb.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # store: magic, nfeat, nclass, mu[16], sd[16], W[16,2], b[2]
    out = struct.pack("<3i", MAGIC, NFEAT, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x414E4F46) { fprintf(stderr, "bad magic\n"); return 3; }
    int nfeat = hd[1], nclass = hd[2];
    if (nfeat != 16 || nclass != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + 4L * (nfeat * 2 + nfeat * nclass + nclass);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    float *mu = (float *)(hd + 3);
    float *sd = mu + nfeat;
    float *W = sd + nfeat;
    float *b = W + (long)nfeat * nclass;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert to float [-4,4]
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        // features
        float sum = 0, sum2 = 0, maxv = -1e9, minv = 1e9;
        for (int j = 0; j < 64; j++) {
            sum += xf[j];
            if (xf[j] > maxv) maxv = xf[j];
            if (xf[j] < minv) minv = xf[j];
        }
        float mu_x = sum / 64.0f;
        for (int j = 0; j < 64; j++) sum2 += (xf[j] - mu_x) * (xf[j] - mu_x);
        float sd_x = sqrtf(sum2 / 64.0f) + 1e-6f;

        feat[0] = mu_x; feat[1] = sd_x; feat[2] = maxv; feat[3] = minv;

        float d[63];
        for (int j = 0; j < 63; j++) d[j] = xf[j+1] - xf[j];
        float sumd = 0, sumd2 = 0, maxd = -1e9, mind = 1e9;
        for (int j = 0; j < 63; j++) {
            sumd += d[j];
            if (d[j] > maxd) maxd = d[j];
            if (d[j] < mind) mind = d[j];
        }
        float mu_d = sumd / 63.0f;
        for (int j = 0; j < 63; j++) sumd2 += (d[j] - mu_d) * (d[j] - mu_d);
        float sd_d = sqrtf(sumd2 / 63.0f) + 1e-6f;
        feat[4] = mu_d; feat[5] = sd_d; feat[6] = maxd; feat[7] = mind;

        int spike_up = 0, spike_down = 0;
        float thr_up = mu_x + 3*sd_x, thr_down = mu_x - 3*sd_x;
        for (int j = 0; j < 64; j++) {
            if (xf[j] > thr_up) spike_up++;
            if (xf[j] < thr_down) spike_down++;
        }
        feat[8] = (float)spike_up; feat[9] = (float)spike_down;

        // autocorr lags 1,2,3
        float var = 0;
        for (int j = 0; j < 64; j++) var += (xf[j] - mu_x) * (xf[j] - mu_x);
        for (int lag = 1; lag <= 3; lag++) {
            float ac = 0;
            if (var > 0) {
                for (int j = 0; j < 64 - lag; j++) ac += (xf[j] - mu_x) * (xf[j+lag] - mu_x);
                ac /= var;
            }
            feat[9 + lag] = ac;
        }

        // zero-cross rate of d
        int zc = 0;
        for (int j = 0; j < 62; j++) if (d[j] * d[j+1] < 0) zc++;
        feat[13] = zc / 62.0f;

        // 2nd diff
        float dd[62];
        for (int j = 0; j < 62; j++) dd[j] = d[j+1] - d[j];
        float sumdd = 0, sumdd2 = 0;
        for (int j = 0; j < 62; j++) sumdd += dd[j];
        float mu_dd = sumdd / 62.0f;
        for (int j = 0; j < 62; j++) sumdd2 += (dd[j] - mu_dd) * (dd[j] - mu_dd);
        float sd_dd = sqrtf(sumdd2 / 62.0f) + 1e-6f;
        feat[14] = mu_dd; feat[15] = sd_dd;

        // normalize with training mu, sd
        for (int j = 0; j < 16; j++) feat[j] = (feat[j] - mu[j]) / sd[j];

        // linear classification
        float score0 = b[0], score1 = b[1];
        for (int j = 0; j < 16; j++) {
            score0 += feat[j] * W[j * 2 + 0];
            score1 += feat[j] * W[j * 2 + 1];
        }
        unsigned char best = (score1 > score0) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```