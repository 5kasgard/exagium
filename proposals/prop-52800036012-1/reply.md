```hypothesis
Family: label-temporal-linear. It augments the raw 64 bytes with first differences (63), second differences (62), and DFT magnitudes at 4 low frequencies (1–4 cycles/window) – 193 features total – then trains a linear classifier (logistic regression) with Adam. The temporal derivatives expose spikes and level shifts; the DFT magnitudes capture frequency changes. All feature statistics (mean/std) are stored in the weights for deterministic z‑scoring at inference. If dev accuracy does not exceed label‑linear by ≥1 pp, the feature set is insufficient for this anomaly type.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # 'ANOM' in little-endian bytes
N_FEAT = 64 + 63 + 62 + 4  # raw, diff1, diff2, dft_mag[1..4]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 193) float32 features."""
    n = X_bytes.shape[0]
    X = X_bytes.astype(np.float32)                # raw bytes 0..255
    raw = X
    diff1 = X[:, 1:] - X[:, :-1]                  # 63
    diff2 = diff1[:, 1:] - diff1[:, :-1]          # 62
    # scaled to approx original [-4, 4] for DFT
    X_scaled = (X / 255.0 * 8.0) - 4.0
    fft = np.fft.rfft(X_scaled, axis=1)           # (n, 33) complex
    dft_mag = np.abs(fft[:, 1:5])                 # k=1,2,3,4 -> (n, 4)
    feats = np.concatenate([raw, diff1, diff2, dft_mag], axis=1)
    return feats.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    feats = compute_features(X_bytes)
    n, d = feats.shape
    assert d == N_FEAT

    mean = feats.mean(axis=0)
    std = feats.std(axis=0)
    std[std == 0] = 1.0
    Z = (feats - mean) / std

    rng = np.random.default_rng(SEED)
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
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<3i", MAGIC, d, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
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

#define MAGIC 0x414E4F4D
#define N_FEAT 193
#define DFT_K 4
#define WIN_LEN 64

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
    if (nw < 12 || hd[0] != MAGIC) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != N_FEAT || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12L + 4L * (d * 2 + d * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 3);
    const float *std  = mean + d;
    const float *W    = std + d;
    const float *b    = W + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    /* Precompute cos/sin for DFT k=1..4, n=0..63 */
    float cos_table[DFT_K][WIN_LEN], sin_table[DFT_K][WIN_LEN];
    for (int k = 0; k < DFT_K; k++) {
        float f = 2.0f * M_PI * (k + 1) / WIN_LEN;
        for (int n = 0; n < WIN_LEN; n++) {
            cos_table[k][n] = cosf(f * n);
            sin_table[k][n] = sinf(f * n);
        }
    }

    float feats[N_FEAT];
    float scaled[WIN_LEN];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != WIN_LEN) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, WIN_LEN); return 3; }

        /* raw bytes as float */
        for (int j = 0; j < WIN_LEN; j++) feats[j] = (float)xi[j];

        /* first differences */
        for (int j = 0; j < WIN_LEN - 1; j++) feats[64 + j] = (float)(xi[j + 1] - xi[j]);

        /* second differences */
        for (int j = 0; j < WIN_LEN - 2; j++) feats[64 + 63 + j] = (float)((xi[j + 2] - xi[j + 1]) - (xi[j + 1] - xi[j]));

        /* scaled signal for DFT */
        for (int j = 0; j < WIN_LEN; j++) scaled[j] = (xi[j] / 255.0f * 8.0f) - 4.0f;

        /* DFT magnitudes at k=1..4 */
        for (int kk = 0; kk < DFT_K; kk++) {
            float re = 0.0f, im = 0.0f;
            for (int n = 0; n < WIN_LEN; n++) {
                re += scaled[n] * cos_table[kk][n];
                im += scaled[n] * sin_table[kk][n];
            }
            feats[64 + 63 + 62 + kk] = sqrtf(re * re + im * im);
        }

        /* z-score and linear logits */
        for (int c = 0; c < C; c++) logits[c] = b[c];
        for (int j = 0; j < d; j++) {
            float z = (feats[j] - mean[j]) / std[j];
            for (int c = 0; c < C; c++) logits[c] += z * W[(long)j * C + c];
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```