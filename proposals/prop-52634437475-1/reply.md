```hypothesis
Family: label-anommlp (feature MLP for anomaly detection). Hand-crafted time-domain features (mean, std, half-window stats, differences, autocorrelations) capture spikes, level shifts, and frequency changes better than raw bytes. A small MLP (20→32→2) on these features should exceed linear accuracy with modest CPU cost. Failure: if feature set misses frequency-change signature, accuracy stays near linear (~0.94).
```
```python
"""label-anommlp: feature-based MLP for anomaly detection on 64-sample windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (20): overall mean/std/max/min/range, first/second half mean/std/max/min/range,
diff of half means/stds, mean|diff| whole/half1/half2, max|diff2|, autocorr lag1 whole/half1/half2.
MLP: 20→32 ReLU→2, Adam lr=3e-3 L2=1e-4 batch=64 epochs=min(100,ceil(600000/n))."""
import json, math, struct, sys
import numpy as np

H = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 20  # number of features

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def bytes_to_float(arr):
    # inverse of (x+4)/8*255 rounded clipped
    return (arr.astype(np.float32) / 255.0 * 8.0) - 4.0

def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    x = bytes_to_float(X)  # (n,64) float32
    feats = np.zeros((n, F), dtype=np.float32)
    # overall
    feats[:,0] = x.mean(axis=1)
    feats[:,1] = x.std(axis=1)
    feats[:,2] = x.max(axis=1)
    feats[:,3] = x.min(axis=1)
    feats[:,4] = feats[:,2] - feats[:,3]
    # halves
    x1 = x[:,:32]
    x2 = x[:,32:]
    feats[:,5] = x1.mean(axis=1)
    feats[:,6] = x1.std(axis=1)
    feats[:,7] = x1.max(axis=1)
    feats[:,8] = x1.min(axis=1)
    feats[:,9] = feats[:,7] - feats[:,8]
    feats[:,10] = x2.mean(axis=1)
    feats[:,11] = x2.std(axis=1)
    feats[:,12] = x2.max(axis=1)
    feats[:,13] = x2.min(axis=1)
    feats[:,14] = feats[:,12] - feats[:,13]
    # half differences
    feats[:,15] = feats[:,10] - feats[:,5]  # mean diff
    feats[:,16] = feats[:,11] - feats[:,6]  # std diff
    # first differences
    d1 = x[:,1:] - x[:,:-1]  # (n,63)
    feats[:,17] = np.abs(d1).mean(axis=1)
    feats[:,18] = np.abs(d1[:,:31]).mean(axis=1)
    feats[:,19] = np.abs(d1[:,31:]).mean(axis=1)
    # second difference max abs (spike)
    d2 = d1[:,1:] - d1[:,:-1]  # (n,62)
    feats = np.column_stack([feats, np.abs(d2).max(axis=1)])
    # autocorrelation lag 1
    xm = x - x.mean(axis=1, keepdims=True)
    num = (xm[:,:-1] * xm[:,1:]).sum(axis=1)
    den = (xm * xm).sum(axis=1) + 1e-8
    feats = np.column_stack([feats, num/den])
    # half autocorrs
    xm1 = x1 - x1.mean(axis=1, keepdims=True)
    num1 = (xm1[:,:-1] * xm1[:,1:]).sum(axis=1)
    den1 = (xm1 * xm1).sum(axis=1) + 1e-8
    feats = np.column_stack([feats, num1/den1])
    xm2 = x2 - x2.mean(axis=1, keepdims=True)
    num2 = (xm2[:,:-1] * xm2[:,1:]).sum(axis=1)
    den2 = (xm2 * xm2).sum(axis=1) + 1e-8
    feats = np.column_stack([feats, num2/den2])
    return feats.astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Z = extract_features(X)
    n, f = Z.shape
    assert f == F
    # normalize features
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (f, H)) * math.sqrt(6.0 / f)).astype(np.float32)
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
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            h = np.maximum(z @ W1 + b1, 0)
            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (h > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # pack weights: magic, F, H, C, mu[F], sd[F], W1[f,H], b1[H], W2[H,C], b2[C]
    magic = 0x414E4F4D  # 'ANOM'
    out = struct.pack("<4i", magic, f, H, C)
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
/* label-anommlp inference: ./infer weights.bin in.rec N
 * Features: 20 time-domain stats, MLP 20->32 ReLU->2. */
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
    float *w = (float *)slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)w;
    if (hdr[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hdr[1], H = hdr[2], C = hdr[3];
    if (F != 20 || H != 32 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * (2*F + F*H + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    float *mu = w + 4;
    float *sd = mu + F;
    float *W1 = sd + F;
    float *b1 = W1 + F*H;
    float *W2 = b1 + H;
    float *b2 = W2 + H*C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(F * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *scores = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = xi[j] / 255.0f * 8.0f - 4.0f;
        // overall
        float sum = 0, sum2 = 0, mx = -1e9, mn = 1e9;
        for (int j = 0; j < 64; j++) {
            float v = xf[j];
            sum += v; sum2 += v*v;
            if (v > mx) mx = v; if (v < mn) mn = v;
        }
        float mean = sum / 64.0f;
        float std = sqrtf(sum2/64.0f - mean*mean);
        feat[0] = mean; feat[1] = std; feat[2] = mx; feat[3] = mn; feat[4] = mx - mn;
        // halves
        float sum1=0,sum2_1=0,mx1=-1e9,mn1=1e9;
        float sum2h=0,sum2_2=0,mx2=-1e9,mn2=1e9;
        for (int j = 0; j < 32; j++) {
            float v = xf[j];
            sum1 += v; sum2_1 += v*v;
            if (v > mx1) mx1 = v; if (v < mn1) mn1 = v;
            v = xf[j+32];
            sum2h += v; sum2_2 += v*v;
            if (v > mx2) mx2 = v; if (v < mn2) mn2 = v;
        }
        float mean1 = sum1/32.0f, std1 = sqrtf(sum2_1/32.0f - mean1*mean1);
        float mean2 = sum2h/32.0f, std2 = sqrtf(sum2_2/32.0f - mean2*mean2);
        feat[5] = mean1; feat[6] = std1; feat[7] = mx1; feat[8] = mn1; feat[9] = mx1 - mn1;
        feat[10] = mean2; feat[11] = std2; feat[12] = mx2; feat[13] = mn2; feat[14] = mx2 - mn2;
        feat[15] = mean2 - mean1; feat[16] = std2 - std1;
        // first differences
        float d1[63];
        for (int j = 0; j < 63; j++) d1[j] = xf[j+1] - xf[j];
        float mad = 0, mad1 = 0, mad2 = 0;
        for (int j = 0; j < 63; j++) mad += fabsf(d1[j]);
        for (int j = 0; j < 31; j++) mad1 += fabsf(d1[j]);
        for (int j = 31; j < 63; j++) mad2 += fabsf(d1[j]);
        feat[17] = mad / 63.0f;
        feat[18] = mad1 / 31.0f;
        feat[19] = mad2 / 32.0f;
        // second difference max abs
        float max_d2 = 0;
        for (int j = 0; j < 62; j++) {
            float d2 = fabsf(d1[j+1] - d1[j]);
            if (d2 > max_d2) max_d2 = d2;
        }
        feat[20] = max_d2;
        // autocorr lag1 whole
        float num = 0, den = 0;
        for (int j = 0; j < 63; j++) {
            float a = xf[j] - mean;
            float b = xf[j+1] - mean;
            num += a * b;
            den += a * a;
        }
        den += xf[63]*xf[63]; // last term for den
        feat[21] = num / (den + 1e-8f);
        // half1 autocorr
        num = 0; den = 0;
        for (int j = 0; j < 31; j++) {
            float a = xf[j] - mean1;
            float b = xf[j+1] - mean1;
            num += a * b;
            den += a * a;
        }
        den += (xf[31]-mean1)*(xf[31]-mean1);
        feat[22] = num / (den + 1e-8f);
        // half2 autocorr
        num = 0; den = 0;
        for (int j = 32; j < 63; j++) {
            float a = xf[j] - mean2;
            float b = xf[j+1] - mean2;
            num += a * b;
            den += a * a;
        }
        den += (xf[63]-mean2)*(xf[63]-mean2);
        feat[23] = num / (den + 1e-8f);
        // normalize
        for (int j = 0; j < F; j++) feat[j] = (feat[j] - mu[j]) / sd[j];
        // MLP forward
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int j = 0; j < F; j++) acc += feat[j] * W1[j*H + h];
            hidden[h] = acc > 0 ? acc : 0;
        }
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[h*C + c];
            scores[c] = acc;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```