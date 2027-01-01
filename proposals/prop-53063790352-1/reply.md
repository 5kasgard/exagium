```hypothesis
Family: tsfeat-linear (time-series feature extractor + linear classifier).
Why: The anomaly types (spike, level shift, frequency change) have distinct signatures in simple time-domain statistics (max diff, mean shift, autocorrelation). A handcrafted 16-feature vector captures these with far fewer parameters than per-byte tables, so inference is faster and the linear decision boundary is easier to learn on 4k samples. The features use only +,-,*,/ so Python/C numerics match exactly.
Failure sign: Dev accuracy ≤ 0.9695 (label-linear's best) or instructions/item ≥ 51793 (current best cost).
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x5453464C  # 'TSFL'
N_FEAT = 16
N_CLASS = 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    x = X.astype(np.float32)
    # 0: mean
    f[:,0] = x.mean(axis=1)
    # 1: variance
    f[:,1] = x.var(axis=1)
    # 2: max
    f[:,2] = x.max(axis=1)
    # 3: min
    f[:,3] = x.min(axis=1)
    # 4: max |first diff|
    d1 = np.abs(x[:,1:] - x[:,:-1])
    f[:,4] = d1.max(axis=1)
    # 5: max |second diff|
    d2 = np.abs(x[:,2:] - 2*x[:,1:-1] + x[:,:-2])
    f[:,5] = d2.max(axis=1)
    # 6: mean first half - mean second half
    f[:,6] = x[:,:32].mean(axis=1) - x[:,32:].mean(axis=1)
    # 7: var first half - var second half
    f[:,7] = x[:,:32].var(axis=1) - x[:,32:].var(axis=1)
    # 8-11: autocorr at lags 1,2,4,8,16
    lags = [1,2,4,8,16]
    xc = x - x.mean(axis=1, keepdims=True)
    denom = (xc*xc).sum(axis=1) + 1e-8
    for idx, lag in enumerate(lags):
        num = (xc[:,:-lag] * xc[:,lag:]).sum(axis=1)
        f[:,8+idx] = num / denom
    # 13: sum of squared first diffs
    f[:,13] = (d1*d1).sum(axis=1)
    # 14: sum of squared second diffs
    f[:,14] = (d2*d2).sum(axis=1)
    # 15: range
    f[:,15] = f[:,2] - f[:,3]
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == N_CLASS
    Z = compute_features(X)
    n, k = Z.shape
    assert k == N_FEAT

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(axis=0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

    out = struct.pack("<3i", MAGIC, N_FEAT, N_CLASS)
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x5453464C) { fprintf(stderr, "bad weights\n"); return 3; }
    int nfeat = hd[1], nclass = hd[2];
    if (nfeat != 16 || nclass != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 12 + 4L * (nfeat * nclass + nclass);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 3);
    const float *b = W + nfeat * nclass;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        /* compute 16 features */
        float mean = 0.0f, var = 0.0f, maxv = -1e9f, minv = 1e9f;
        for (int j = 0; j < 64; j++) { mean += xf[j]; if (xf[j] > maxv) maxv = xf[j]; if (xf[j] < minv) minv = xf[j]; }
        mean /= 64.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; var += d*d; }
        var /= 64.0f;

        float max_d1 = 0.0f, max_d2 = 0.0f, sum_d1sq = 0.0f, sum_d2sq = 0.0f;
        for (int j = 1; j < 64; j++) {
            float d = fabsf(xf[j] - xf[j-1]);
            if (d > max_d1) max_d1 = d;
            sum_d1sq += d*d;
        }
        for (int j = 2; j < 64; j++) {
            float d = fabsf(xf[j] - 2.0f*xf[j-1] + xf[j-2]);
            if (d > max_d2) max_d2 = d;
            sum_d2sq += d*d;
        }

        float mean1 = 0.0f, mean2 = 0.0f, var1 = 0.0f, var2 = 0.0f;
        for (int j = 0; j < 32; j++) mean1 += xf[j];
        for (int j = 32; j < 64; j++) mean2 += xf[j];
        mean1 /= 32.0f; mean2 /= 32.0f;
        for (int j = 0; j < 32; j++) { float d = xf[j] - mean1; var1 += d*d; }
        for (int j = 32; j < 64; j++) { float d = xf[j] - mean2; var2 += d*d; }
        var1 /= 32.0f; var2 /= 32.0f;

        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = xf[j] - mean;
        float denom = 0.0f;
        for (int j = 0; j < 64; j++) denom += xc[j]*xc[j];
        denom += 1e-8f;

        float ac[5];
        int lags[5] = {1,2,4,8,16};
        for (int li = 0; li < 5; li++) {
            int lag = lags[li];
            float num = 0.0f;
            for (int j = 0; j < 64 - lag; j++) num += xc[j] * xc[j+lag];
            ac[li] = num / denom;
        }

        feat[0] = mean;
        feat[1] = var;
        feat[2] = maxv;
        feat[3] = minv;
        feat[4] = max_d1;
        feat[5] = max_d2;
        feat[6] = mean1 - mean2;
        feat[7] = var1 - var2;
        feat[8] = ac[0];
        feat[9] = ac[1];
        feat[10] = ac[2];
        feat[11] = ac[3];
        feat[12] = ac[4];
        feat[13] = sum_d1sq;
        feat[14] = sum_d2sq;
        feat[15] = maxv - minv;

        float score0 = b[0], score1 = b[1];
        for (int j = 0; j < nfeat; j++) {
            score0 += feat[j] * W[j*2 + 0];
            score1 += feat[j] * W[j*2 + 1];
        }
        unsigned char best = (score1 > score0) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```