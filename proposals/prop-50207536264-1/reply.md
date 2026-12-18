```hypothesis
Family: label-anomfeat (handcrafted temporal features + logistic regression).
Why: The anomalies are spikes, level shifts, and frequency changes in 64-sample sinusoids.
     10 statistical features (mean, std, min, max, max/mean absolute 1st/2nd differences,
     zero-crossing rate of 1st diff, signal energy) capture these distortions better than raw bytes.
     A linear model on 10 features is ~6x smaller and faster than label-linear's 64-byte table.
Failure: If dev accuracy <= label-linear (once recorded) or instructions/item >= label-linear.
```
```python
"""label-anomfeat: 10 handcrafted features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weight format (little-endian):
  uint32 magic=0x414E4F4D ('ANOM')
  uint32 F=10, uint32 C=2
  float32 mean[F], std[F] (std>0)
  float32 W[F*C], b[C] (row-major)"""
import json, struct, sys, math
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F, C = 10, 2  # feature dim, classes
MAGIC = 0x414E4F4D  # 'ANOM'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def featurize(X):  # X: (n, 64) uint8 -> (n, F) float32
    n = X.shape[0]
    x = X.astype(np.float32)  # 0..255
    feat = np.empty((n, F), np.float32)
    # 0: mean
    feat[:,0] = x.mean(axis=1)
    # 1: std
    feat[:,1] = x.std(axis=1)
    # 2: min
    feat[:,2] = x.min(axis=1)
    # 3: max
    feat[:,3] = x.max(axis=1)
    # first differences (63)
    d1 = x[:,1:] - x[:,:-1]
    # 4: max |d1|
    feat[:,4] = np.abs(d1).max(axis=1)
    # 5: mean |d1|
    feat[:,5] = np.abs(d1).mean(axis=1)
    # second differences (62)
    d2 = d1[:,1:] - d1[:,:-1]
    # 6: max |d2|
    feat[:,6] = np.abs(d2).max(axis=1)
    # 7: mean |d2|
    feat[:,7] = np.abs(d2).mean(axis=1)
    # 8: zero-crossing rate of d1 (sign changes)
    sgn = np.sign(d1)
    zc = (sgn[:,1:] * sgn[:,:-1] < 0).sum(axis=1).astype(np.float32)
    feat[:,8] = zc / 62.0  # normalize by max possible
    # 9: energy (sum of squares)
    feat[:,9] = (x*x).sum(axis=1)
    return feat

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    Z = featurize(X)
    # standardize features
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd
    # logistic regression (Adam)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # pack weights
    out = struct.pack("<3I", MAGIC, F, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-anomfeat inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t*)wb;
    if (hdr[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t F = hdr[1], C = hdr[2];
    if (F != 10 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t exp = 12 + 4*F*2 + 4*F*C + 4*C;
    if (nw != (long)exp) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float*)(hdr + 3);
    const float *sd = mu + F;
    const float *W  = sd + F;
    const float *b  = W + F*C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], score[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        /* compute features */
        float sum = 0, sum2 = 0;
        float minv = 255, maxv = 0;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v; sum2 += v*v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean = sum / 64.0f;
        feat[0] = mean;
        feat[1] = sqrtf(fmaxf(0.0f, sum2/64.0f - mean*mean));
        feat[2] = minv;
        feat[3] = maxv;
        /* first differences */
        float max_d1 = 0, sum_d1 = 0;
        float prev = xi[0];
        float d1[63];
        for (int j = 1; j < 64; j++) {
            float cur = xi[j];
            float diff = cur - prev;
            d1[j-1] = diff;
            float ad = fabsf(diff);
            if (ad > max_d1) max_d1 = ad;
            sum_d1 += ad;
            prev = cur;
        }
        feat[4] = max_d1;
        feat[5] = sum_d1 / 63.0f;
        /* second differences */
        float max_d2 = 0, sum_d2 = 0;
        for (int j = 1; j < 63; j++) {
            float diff = d1[j] - d1[j-1];
            float ad = fabsf(diff);
            if (ad > max_d2) max_d2 = ad;
            sum_d2 += ad;
        }
        feat[6] = max_d2;
        feat[7] = sum_d2 / 62.0f;
        /* zero-crossing rate of d1 */
        int zc = 0;
        for (int j = 1; j < 63; j++) {
            if (d1[j] * d1[j-1] < 0) zc++;
        }
        feat[8] = zc / 62.0f;
        /* energy */
        feat[9] = sum2;
        /* standardize and classify */
        for (int f = 0; f < 10; f++) feat[f] = (feat[f] - mu[f]) / sd[f];
        score[0] = b[0]; score[1] = b[1];
        for (int f = 0; f < 10; f++) {
            score[0] += feat[f] * W[f*2 + 0];
            score[1] += feat[f] * W[f*2 + 1];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```