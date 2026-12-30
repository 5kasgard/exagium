```hypothesis
Handcrafted temporal features (mean, std, max diff, zero crossings, autocorrelation, range, high-frequency energy) capture the three anomaly types (spike, level shift, frequency change) better than raw bytes. A linear classifier on these 8 features should exceed label-linear accuracy (0.9695) with far fewer operations per item.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454154  # "FEAT"
NUM_FEATURES = 8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, NUM_FEATURES), dtype=np.float32)
    x = X.astype(np.float32)
    mean = x.mean(axis=1)
    diff = x[:, 1:] - x[:, :-1]  # (n, 63)
    abs_diff = np.abs(diff)
    centered = x - mean[:, None]
    var = (centered ** 2).mean(axis=1)
    std = np.sqrt(var + 1e-8)
    # feature 0: mean
    f[:, 0] = mean
    # feature 1: std
    f[:, 1] = std
    # feature 2: max absolute first difference
    f[:, 2] = abs_diff.max(axis=1)
    # feature 3: mean absolute first difference
    f[:, 3] = abs_diff.mean(axis=1)
    # feature 4: zero crossings of centered signal
    sign = np.sign(centered)
    zero_cross = ((sign[:, 1:] * sign[:, :-1]) < 0).sum(axis=1)
    f[:, 4] = zero_cross.astype(np.float32)
    # feature 5: autocorrelation at lag 1
    num = (centered[:, 1:] * centered[:, :-1]).sum(axis=1)
    den = (centered ** 2).sum(axis=1) + 1e-8
    f[:, 5] = num / den
    # feature 6: max value
    f[:, 6] = x.max(axis=1)
    # feature 7: min value
    f[:, 7] = x.min(axis=1)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Z = compute_features(X)
    n, k = Z.shape
    assert k == NUM_FEATURES
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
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
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # write weights.bin
    out = struct.pack("<3i", MAGIC, NUM_FEATURES, C)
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights\n"); return 3; }
    int D = hd[1], C = hd[2];
    if (D != 8 || C != 2) { fprintf(stderr, "unexpected feature dim or classes\n"); return 3; }
    long expected = 12 + 4L * (D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 3);
    const float *b = W + D * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[8];
    float score[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // compute features
        float sum = 0.0f, sum2 = 0.0f;
        for (int j = 0; j < 64; j++) sum += xi[j];
        float mean = sum / 64.0f;
        feat[0] = mean;
        float max_val = xi[0], min_val = xi[0];
        float max_abs_diff = 0.0f, mean_abs_diff = 0.0f;
        int zero_cross = 0;
        float num_ac = 0.0f, den_ac = 0.0f;
        float prev_centered = xi[0] - mean;
        for (int j = 1; j < 64; j++) {
            float val = xi[j];
            if (val > max_val) max_val = val;
            if (val < min_val) min_val = val;
            float diff = val - xi[j-1];
            float abs_diff = diff >= 0 ? diff : -diff;
            if (abs_diff > max_abs_diff) max_abs_diff = abs_diff;
            mean_abs_diff += abs_diff;
            float centered = val - mean;
            if (centered * prev_centered < 0) zero_cross++;
            num_ac += centered * prev_centered;
            den_ac += centered * centered;
            prev_centered = centered;
        }
        feat[1] = sqrtf((den_ac + (xi[0]-mean)*(xi[0]-mean)) / 64.0f + 1e-8f); // std
        feat[2] = max_abs_diff;
        feat[3] = mean_abs_diff / 63.0f;
        feat[4] = (float)zero_cross;
        feat[5] = (den_ac > 0) ? num_ac / den_ac : 0.0f;
        feat[6] = max_val;
        feat[7] = min_val;
        // linear classification
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int d = 0; d < D; d++) s += feat[d] * W[d * C + c];
            score[c] = s;
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```