```hypothesis
Family: label-diff-linear. It augments the raw 64 bytes with first/second differences and a few global statistics, then trains a linear model. The anomalies (spike, level shift, frequency change) manifest strongly in differences, so a linear model on these features should outperform label-linear on raw bytes. If dev accuracy does not improve, the raw bytes already contain sufficient linear signal or the added features introduce noise.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x444C4631  # "DLF1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):
    # X: (n, 64) uint8
    n = X.shape[0]
    Xf = X.astype(np.float32)
    # original 64
    feats = [Xf]
    # first differences: 63
    diff1 = Xf[:, 1:] - Xf[:, :-1]
    feats.append(diff1)
    # second differences: 62
    diff2 = diff1[:, 1:] - diff1[:, :-1]
    feats.append(diff2)
    # global stats on original
    feats.append(Xf.mean(axis=1, keepdims=True))
    feats.append(Xf.std(axis=1, keepdims=True))
    feats.append(Xf.min(axis=1, keepdims=True))
    feats.append(Xf.max(axis=1, keepdims=True))
    # global stats on first differences
    feats.append(diff1.mean(axis=1, keepdims=True))
    feats.append(diff1.std(axis=1, keepdims=True))
    feats.append(np.abs(diff1).max(axis=1, keepdims=True))
    # global stats on second differences
    feats.append(diff2.mean(axis=1, keepdims=True))
    feats.append(diff2.std(axis=1, keepdims=True))
    feats.append(np.abs(diff2).max(axis=1, keepdims=True))
    return np.concatenate(feats, axis=1).astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    Z = extract_features(X_raw)
    n, d = Z.shape

    # standardize features
    mu = Z.mean(axis=0)
    sigma = Z.std(axis=0)
    sigma[sigma == 0] = 1.0
    Z = (Z - mu) / sigma

    # linear model: W (d, C), b (C)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights.bin
    # magic, d, C
    # mu[d], sigma[d], W[d*C], b[C]
    out = struct.pack("<3i", MAGIC, d, C)
    out += mu.astype("<f4").tobytes()
    out += sigma.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x444C4631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    size_t expected = 12 + (size_t)d * 2 * 4 + (size_t)d * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 3);
    const float *sigma = mu + d;
    const float *W = sigma + d;
    const float *b = W + (size_t)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * d);
    float *logits = malloc(sizeof(float) * C);
    unsigned char *rec_bytes = malloc(64);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        memcpy(rec_bytes, xi, 64);

        // original 64
        for (int j = 0; j < 64; j++) feat[j] = (float)rec_bytes[j];
        // first differences 63
        for (int j = 0; j < 63; j++) feat[64 + j] = (float)rec_bytes[j+1] - (float)rec_bytes[j];
        // second differences 62
        for (int j = 0; j < 62; j++) feat[64 + 63 + j] = feat[64 + j + 1] - feat[64 + j];
        // global stats
        float sum = 0, sum2 = 0, minv = 255, maxv = 0;
        for (int j = 0; j < 64; j++) {
            float v = (float)rec_bytes[j];
            sum += v; sum2 += v*v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean = sum / 64.0f;
        float std = sqrtf(sum2 / 64.0f - mean*mean);
        feat[64+63+62] = mean;
        feat[64+63+62+1] = std;
        feat[64+63+62+2] = minv;
        feat[64+63+62+3] = maxv;
        // first diff stats
        float sum_d1 = 0, sum2_d1 = 0, max_abs_d1 = 0;
        for (int j = 0; j < 63; j++) {
            float v = feat[64 + j];
            sum_d1 += v; sum2_d1 += v*v;
            float av = fabsf(v);
            if (av > max_abs_d1) max_abs_d1 = av;
        }
        feat[64+63+62+4] = sum_d1 / 63.0f;
        feat[64+63+62+5] = sqrtf(sum2_d1 / 63.0f - feat[64+63+62+4]*feat[64+63+62+4]);
        feat[64+63+62+6] = max_abs_d1;
        // second diff stats
        float sum_d2 = 0, sum2_d2 = 0, max_abs_d2 = 0;
        for (int j = 0; j < 62; j++) {
            float v = feat[64+63 + j];
            sum_d2 += v; sum2_d2 += v*v;
            float av = fabsf(v);
            if (av > max_abs_d2) max_abs_d2 = av;
        }
        feat[64+63+62+7] = sum_d2 / 62.0f;
        feat[64+63+62+8] = sqrtf(sum2_d2 / 62.0f - feat[64+63+62+7]*feat[64+63+62+7]);
        feat[64+63+62+9] = max_abs_d2;

        // standardize
        for (int j = 0; j < d; j++) {
            feat[j] = (feat[j] - mu[j]) / sigma[j];
        }

        // compute logits
        for (int c = 0; c < C; c++) logits[c] = b[c];
        for (int j = 0; j < d; j++) {
            float f = feat[j];
            for (int c = 0; c < C; c++) logits[c] += f * W[(size_t)j * C + c];
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```