```hypothesis
Anomalies are strong (6–8 σ) spikes, level shifts, or frequency changes in 64-sample noisy sinusoids.
Handcrafted features targeting each type (max local deviation, half-window mean/std diff, zero-crossing rate,
lag-1 autocorrelation, moments) are highly discriminative. Logistic regression on ~21 features needs only
a few hundred FLOPs/item and should match CNN accuracy (≈0.98) at far lower cost. If dev accuracy < 0.975
the feature set is insufficient.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F46  # "ANOF"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, 21), dtype=np.float32)
    xf = X.astype(np.float32)
    mean = xf.mean(axis=1)
    std = xf.std(axis=1) + 1e-6
    centered = xf - mean[:, None]
    # 0: mean
    f[:, 0] = mean
    # 1: std
    f[:, 1] = std
    # 2: min
    f[:, 2] = xf.min(axis=1)
    # 3: max
    f[:, 3] = xf.max(axis=1)
    # 4: range
    f[:, 4] = f[:, 3] - f[:, 2]
    # 5: mean first 32
    f[:, 5] = xf[:, :32].mean(axis=1)
    # 6: mean last 32
    f[:, 6] = xf[:, 32:].mean(axis=1)
    # 7: std first 32
    f[:, 7] = xf[:, :32].std(axis=1)
    # 8: std last 32
    f[:, 8] = xf[:, 32:].std(axis=1)
    # 9: |diff mean halves|
    f[:, 9] = np.abs(f[:, 5] - f[:, 6])
    # 10: |diff std halves|
    f[:, 10] = np.abs(f[:, 7] - f[:, 8])
    # 11: max |dev from global mean|
    f[:, 11] = np.abs(centered).max(axis=1)
    # 12: max |dev from local median (window 5)|
    # vectorized via sorting each window (n*64*5 log 5 is fine for n=4000)
    max_local_dev = np.zeros(n, dtype=np.float32)
    for i in range(64):
        lo, hi = max(0, i-2), min(64, i+3)
        window = xf[:, lo:hi]
        med = np.median(window, axis=1)
        dev = np.abs(xf[:, i] - med)
        max_local_dev = np.maximum(max_local_dev, dev)
    f[:, 12] = max_local_dev
    # 13: zero crossings of centered signal
    zc = ((centered[:, :-1] * centered[:, 1:]) < 0).sum(axis=1)
    f[:, 13] = zc.astype(np.float32)
    # 14: lag-1 autocorrelation of centered signal
    num = (centered[:, :-1] * centered[:, 1:]).sum(axis=1)
    den = (centered * centered).sum(axis=1) + 1e-6
    f[:, 14] = num / den
    # 15: max first difference
    fd = np.abs(xf[:, 1:] - xf[:, :-1]).max(axis=1)
    f[:, 15] = fd
    # 16: mean abs first difference
    f[:, 16] = np.abs(xf[:, 1:] - xf[:, :-1]).mean(axis=1)
    # 17: 5th percentile (index 3 of 64)
    f[:, 17] = np.percentile(xf, 5, axis=1)
    # 18: 95th percentile (index 60)
    f[:, 18] = np.percentile(xf, 95, axis=1)
    # 19: skewness
    f[:, 19] = (centered**3).mean(axis=1) / (std**3)
    # 20: excess kurtosis
    f[:, 20] = (centered**4).mean(axis=1) / (std**4) - 3.0
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    # features
    F = extract_features(X)          # (n, 21)
    n, d = F.shape
    # z-score features on train
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0) + 1e-6
    Z = (F - f_mean) / f_std        # (n, d)
    # logistic regression (softmax over C classes)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    # pack weights: magic, d, C, f_mean[d], f_std[d], W[d*C], b[C]
    out = struct.pack("<3I", MAGIC, d, C)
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

/* insertion sort for tiny arrays */
static void sort5(float *a, int n) {
    for (int i=1;i<n;i++) { float v=a[i]; int j=i-1; while(j>=0&&a[j]>v){a[j+1]=a[j];j--;} a[j+1]=v; }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t*)wb;
    if (nw < 12 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != 21 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12L + 4L*d*2 + 4L*d*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *f_mean = (const float*)(hd + 3);
    const float *f_std  = f_mean + d;
    const float *W      = f_std + d;
    const float *b      = W + (long)d*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[21], z[21], score[2];

    for (long rec_idx = 0; rec_idx < N; rec_idx++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", rec_idx, k); return 3; }

        /* compute 21 features on the 64 bytes */
        float sum = 0, sum2 = 0;
        float minv = 255, maxv = 0;
        for (int i=0;i<64;i++) { float v=xi[i]; sum+=v; sum2+=v*v; if(v<minv)minv=v; if(v>maxv)maxv=v; }
        float mean = sum/64.0f;
        float std = sqrtf(sum2/64.0f - mean*mean) + 1e-6f;
        float centered[64];
        for (int i=0;i<64;i++) centered[i] = xi[i] - mean;

        feat[0] = mean;
        feat[1] = std;
        feat[2] = minv;
        feat[3] = maxv;
        feat[4] = maxv - minv;

        float sum_f32=0, sum_l32=0, sum2_f32=0, sum2_l32=0;
        for (int i=0;i<32;i++) { float v=xi[i]; sum_f32+=v; sum2_f32+=v*v; }
        for (int i=32;i<64;i++) { float v=xi[i]; sum_l32+=v; sum2_l32+=v*v; }
        float mean_f32 = sum_f32/32.0f, mean_l32 = sum_l32/32.0f;
        float std_f32 = sqrtf(sum2_f32/32.0f - mean_f32*mean_f32);
        float std_l32 = sqrtf(sum2_l32/32.0f - mean_l32*mean_l32);
        feat[5] = mean_f32; feat[6] = mean_l32;
        feat[7] = std_f32;  feat[8] = std_l32;
        feat[9] = fabsf(mean_f32 - mean_l32);
        feat[10] = fabsf(std_f32 - std_l32);

        float max_dev_global = 0;
        for (int i=0;i<64;i++) { float d=fabsf(centered[i]); if(d>max_dev_global)max_dev_global=d; }
        feat[11] = max_dev_global;

        float max_local_dev = 0;
        for (int i=0;i<64;i++) {
            int lo = i-2; if(lo<0)lo=0;
            int hi = i+3; if(hi>64)hi=64;
            int w = hi-lo;
            float window[5];
            for(int j=0;j<w;j++) window[j]=xi[lo+j];
            sort5(window, w);
            float med = window[w/2];
            float d = fabsf(xi[i] - med);
            if(d>max_local_dev) max_local_dev=d;
        }
        feat[12] = max_local_dev;

        int zc = 0;
        for (int i=0;i<63;i++) if (centered[i]*centered[i+1] < 0) zc++;
        feat[13] = (float)zc;

        float num=0, den=0;
        for (int i=0;i<63;i++) num += centered[i]*centered[i+1];
        for (int i=0;i<64;i++) den += centered[i]*centered[i];
        feat[14] = (den>0) ? num/den : 0.0f;

        float max_fd = 0, sum_fd = 0;
        for (int i=0;i<63;i++) { float d=fabsf(xi[i+1]-xi[i]); if(d>max_fd)max_fd=d; sum_fd+=d; }
        feat[15] = max_fd;
        feat[16] = sum_fd/63.0f;

        /* percentiles via sorting copy */
        float sorted[64];
        memcpy(sorted, xi, 64);
        for (int i=1;i<64;i++) { float v=sorted[i]; int j=i-1; while(j>=0&&sorted[j]>v){sorted[j+1]=sorted[j];j--;} sorted[j+1]=v; }
        feat[17] = sorted[3];   // 5th percentile ~ index 3
        feat[18] = sorted[60];  // 95th percentile ~ index 60

        float m3=0, m4=0;
        for (int i=0;i<64;i++) { float c=centered[i]; m3+=c*c*c; m4+=c*c*c*c; }
        feat[19] = m3/(64.0f*std*std*std);
        feat[20] = m4/(64.0f*std*std*std*std) - 3.0f;

        /* normalize and classify */
        for (int j=0;j<d;j++) z[j] = (feat[j] - f_mean[j]) / f_std[j];
        for (int c=0;c<C;c++) score[c] = b[c];
        for (int j=0;j<d;j++) {
            const float *w = W + (long)j*C;
            for (int c=0;c<C;c++) score[c] += z[j] * w[c];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```