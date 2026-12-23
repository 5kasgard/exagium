```hypothesis
Family: label-featmlp (statistical features + 1-hidden-layer MLP). The 64-byte windows are quantized noisy sinusoids; anomalies are spikes, level shifts, or frequency changes. Per-position linear models (label-linear) ignore temporal structure. Sixteen hand-crafted features (mean, std, min, max, mean/max abs deviation, 1st/2nd difference stats, autocorr lags 1-2, zero-crossing rate, tail fractions, energy, range) capture all three anomaly types in O(64) time. A tiny MLP (16→32→2, ReLU) on z-scored features should beat label-linear accuracy with similar CPU cost (~2k ops/item). Failure: if feature set misses a subtle anomaly pattern or MLP overfits the 10% anomaly rate.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
H = 32
N_FEAT = 16
MAGIC = 0x464D4C31  # "FML1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):
    n, d = X.shape
    assert d == 64
    f = (X.astype(np.float32) - 127.5) / 127.5
    feats = np.zeros((n, N_FEAT), np.float32)
    mu = f.mean(axis=1)
    sd = f.std(axis=1) + 1e-8
    feats[:, 0] = mu
    feats[:, 1] = sd
    feats[:, 2] = f.min(axis=1)
    feats[:, 3] = f.max(axis=1)
    feats[:, 4] = np.mean(np.abs(f - mu[:, None]), axis=1)
    feats[:, 5] = np.max(np.abs(f - mu[:, None]), axis=1)
    diff1 = np.abs(f[:, 1:] - f[:, :-1])
    feats[:, 6] = diff1.mean(axis=1)
    feats[:, 7] = diff1.max(axis=1)
    diff2 = np.abs(f[:, 2:] - 2*f[:, 1:-1] + f[:, :-2])
    feats[:, 8] = diff2.mean(axis=1)
    feats[:, 9] = diff2.max(axis=1)
    num1 = np.sum(f[:, :-1] * f[:, 1:], axis=1)
    den = np.sum(f * f, axis=1) + 1e-8
    feats[:, 10] = num1 / den
    num2 = np.sum(f[:, :-2] * f[:, 2:], axis=1)
    feats[:, 11] = num2 / den
    z = f - mu[:, None]
    zc = np.sum((z[:, :-1] * z[:, 1:]) < 0, axis=1)
    feats[:, 12] = zc / 63.0
    feats[:, 13] = np.mean(f > mu[:, None] + 3*sd[:, None], axis=1)
    feats[:, 14] = np.mean(f < mu[:, None] - 3*sd[:, None], axis=1)
    feats[:, 15] = np.mean(f * f, axis=1)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Z = extract_features(X)
    rng = np.random.default_rng(SEED)
    f_mu = Z.mean(axis=0)
    f_sd = Z.std(axis=0) + 1e-8
    Z = (Z - f_mu) / f_sd
    n, k = Z.shape
    assert k == N_FEAT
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
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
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
    out = struct.pack("<4i", MAGIC, N_FEAT, H, C)
    out += f_mu.astype("<f4").tobytes()
    out += f_sd.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_feat = hd[1], H = hd[2], C = hd[3];
    if (n_feat != 16 || C != 2 || H != 32) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 16 + (size_t)n_feat * 4 * 2 + (size_t)n_feat * H * 4 + H * 4 + (size_t)H * C * 4 + C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    const float *f_mu = p; p += n_feat;
    const float *f_sd = p; p += n_feat;
    const float *W1 = p; p += (size_t)n_feat * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += (size_t)H * C;
    const float *b2 = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], hidden[32], scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        float sum = 0.0f, sum2 = 0.0f;
        float fmin = 255.0f, fmax = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = (xi[j] - 127.5f) / 127.5f;
            sum += v; sum2 += v * v;
            if (v < fmin) fmin = v;
            if (v > fmax) fmax = v;
        }
        float mu = sum / 64.0f;
        float sd = sqrtf(sum2 / 64.0f - mu * mu) + 1e-8f;
        feat[0] = mu; feat[1] = sd; feat[2] = fmin; feat[3] = fmax;
        float mad_sum = 0.0f, mad_max = 0.0f, diff1_sum = 0.0f, diff1_max = 0.0f;
        float diff2_sum = 0.0f, diff2_max = 0.0f, ac1_num = 0.0f, ac2_num = 0.0f;
        int zc = 0, above = 0, below = 0;
        float thr_hi = mu + 3.0f * sd, thr_lo = mu - 3.0f * sd;
        float prev = (xi[0] - 127.5f) / 127.5f;
        for (int j = 1; j < 64; j++) {
            float v = (xi[j] - 127.5f) / 127.5f;
            float dev = fabsf(v - mu);
            mad_sum += dev; if (dev > mad_max) mad_max = dev;
            float d1 = fabsf(v - prev);
            diff1_sum += d1; if (d1 > diff1_max) diff1_max = d1;
            ac1_num += prev * v;
            if ((prev - mu) * (v - mu) < 0) zc++;
            if (v > thr_hi) above++; else if (v < thr_lo) below++;
            if (j >= 2) {
                float v2 = (xi[j-2] - 127.5f) / 127.5f;
                float d2 = fabsf(v - 2.0f * prev + v2);
                diff2_sum += d2; if (d2 > diff2_max) diff2_max = d2;
                ac2_num += v2 * v;
            }
            prev = v;
        }
        feat[4] = mad_sum / 64.0f; feat[5] = mad_max;
        feat[6] = diff1_sum / 63.0f; feat[7] = diff1_max;
        feat[8] = diff2_sum / 62.0f; feat[9] = diff2_max;
        float den = sum2 + 1e-8f;
        feat[10] = ac1_num / den; feat[11] = ac2_num / den;
        feat[12] = zc / 63.0f;
        feat[13] = above / 64.0f; feat[14] = below / 64.0f;
        feat[15] = sum2 / 64.0f;
        for (int j = 0; j < 16; j++) feat[j] = (feat[j] - f_mu[j]) / f_sd[j];
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int j = 0; j < 16; j++) acc += feat[j] * W1[(size_t)j * H + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[(size_t)h * C + c];
            scores[c] = acc;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```