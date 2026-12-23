```hypothesis
Family: label-stat-mlp. Computes 16 handcrafted statistics per 64-byte window (moments, differences, FFT magnitudes) then a tiny 16→16→2 MLP. Anomalies (spike, level shift, freq change) manifest strongly in these statistics: spikes boost max-abs-diff and high-frequency energy; level shifts move the mean; frequency changes alter low-frequency FFT bins. A linear model on raw bytes cannot capture these non-linear interactions efficiently. If dev accuracy ≤ label-linear, the statistics are insufficient or the MLP is under-trained.
```
```python
"""label-stat-mlp: 16 handcrafted stats + 2-layer MLP (16 hidden ReLU).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  uint32 magic=0x53544154 ("STAT"), uint32 version=1,
  uint32 n_stats=16, uint32 H=16, uint32 C=2,
  float32 W1[16*16], b1[16], W2[16*2], b2[2]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS = 1e-3, 1e-4, 64, 100
N_STATS, H, C = 16, 16, 2
MAGIC = 0x53544154  # "STAT"
VERSION = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_stats(X):  # X: (n, 64) uint8 -> (n, 16) float32
    n = X.shape[0]
    x = X.astype(np.float32)  # 0..255
    # Center roughly: original signal was (x+4)/8*255, so mean ~128
    x = x - 128.0
    S = np.zeros((n, N_STATS), dtype=np.float32)

    # 0: mean
    S[:, 0] = x.mean(axis=1)
    # 1: std
    S[:, 1] = x.std(axis=1)
    # 2: min
    S[:, 2] = x.min(axis=1)
    # 3: max
    S[:, 3] = x.max(axis=1)
    # 4: range
    S[:, 4] = S[:, 3] - S[:, 2]

    # 1st differences
    dx = x[:, 1:] - x[:, :-1]  # (n, 63)
    # 5: mean abs diff
    S[:, 5] = np.abs(dx).mean(axis=1)
    # 6: std diff
    S[:, 6] = dx.std(axis=1)
    # 7: max abs diff
    S[:, 7] = np.abs(dx).max(axis=1)

    # 2nd differences
    d2x = dx[:, 1:] - dx[:, :-1]  # (n, 62)
    # 8: mean 2nd diff
    S[:, 8] = d2x.mean(axis=1)
    # 9: std 2nd diff
    S[:, 9] = d2x.std(axis=1)

    # 10: skewness (biased)
    m3 = ((x - S[:, 0:1]) ** 3).mean(axis=1)
    S[:, 10] = m3 / (S[:, 1] ** 3 + 1e-8)
    # 11: kurtosis (excess, biased)
    m4 = ((x - S[:, 0:1]) ** 4).mean(axis=1)
    S[:, 11] = m4 / (S[:, 1] ** 4 + 1e-8) - 3.0

    # FFT magnitudes (real FFT, 33 bins for 64 samples)
    # Use numpy FFT for training; infer will use hand-rolled DFT for 3 bins.
    Xf = np.fft.rfft(x, n=64)  # (n, 33) complex
    mag = np.abs(Xf)
    # 12: fundamental (bin 1)
    S[:, 12] = mag[:, 1]
    # 13: 2nd harmonic (bin 2)
    S[:, 13] = mag[:, 2]
    # 14: 3rd harmonic (bin 3)
    S[:, 14] = mag[:, 3]
    # 15: high-frequency energy (bins 10..32)
    S[:, 15] = (mag[:, 10:] ** 2).sum(axis=1)

    return S


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    S = compute_stats(X)  # (n, 16)
    # Standardize stats on training set
    mu = S.mean(axis=0)
    sd = S.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((S - mu) / sd).astype(np.float32)

    rng = np.random.default_rng(SEED)
    # Init: He for ReLU
    W1 = (rng.normal(0, math.sqrt(2.0 / N_STATS), (N_STATS, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(600000 / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # Softmax + CE grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)  # (B, C)
            # Backprop
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T * (a > 0)
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights + standardization params (mu, sd) for stats
    # We'll bake mu,sd into infer.c as constants (since they're fixed after training).
    # But to keep infer.c generic, we store them in weights.bin after the MLP weights.
    # Format: magic, version, n_stats, H, C, W1, b1, W2, b2, mu[16], sd[16]
    out = struct.pack("<5I", MAGIC, VERSION, N_STATS, H, C)
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-stat-mlp infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0 or 1).
 * Weights format (little-endian):
 *   uint32 magic=0x53544154, version=1, n_stats=16, H=16, C=2
 *   float32 W1[16*16], b1[16], W2[16*2], b2[2], mu[16], sd[16]
 * Stats computed per window: mean, std, min, max, range,
 *   mean|diff|, std(diff), max|diff|, mean(d2), std(d2),
 *   skew, kurtosis, |FFT[1]|, |FFT[2]|, |FFT[3]|, sum_{k>=10}|FFT[k]|^2
 * All arithmetic float32. No allocations in hot loop. */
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

/* Compute 16 statistics for 64 uint8 samples (values 0..255). */
static void compute_stats(const unsigned char *x, float *stats) {
    /* Convert to float centered at 0 (original signal ~[-4,4] scaled to 0..255) */
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i] - 128.0f;

    /* Basic moments */
    float sum = 0.0f, sum2 = 0.0f;
    float xmin = xf[0], xmax = xf[0];
    for (int i = 0; i < 64; i++) {
        float v = xf[i];
        sum += v; sum2 += v * v;
        if (v < xmin) xmin = v;
        if (v > xmax) xmax = v;
    }
    float mean = sum / 64.0f;
    float var = sum2 / 64.0f - mean * mean;
    if (var < 0) var = 0;
    float std = sqrtf(var);
    stats[0] = mean;
    stats[1] = std;
    stats[2] = xmin;
    stats[3] = xmax;
    stats[4] = xmax - xmin;

    /* 1st differences */
    float dx[63];
    float sum_adx = 0.0f, sum_dx = 0.0f, sum_dx2 = 0.0f, max_adx = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = xf[i + 1] - xf[i];
        dx[i] = d;
        float ad = fabsf(d);
        sum_adx += ad;
        sum_dx += d;
        sum_dx2 += d * d;
        if (ad > max_adx) max_adx = ad;
    }
    stats[5] = sum_adx / 63.0f;                    /* mean |diff| */
    float mean_dx = sum_dx / 63.0f;
    stats[6] = sqrtf(fmaxf(0.0f, sum_dx2 / 63.0f - mean_dx * mean_dx)); /* std diff */
    stats[7] = max_adx;                            /* max |diff| */

    /* 2nd differences */
    float d2x[62];
    float sum_d2 = 0.0f, sum_d2_2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d2 = dx[i + 1] - dx[i];
        d2x[i] = d2;
        sum_d2 += d2;
        sum_d2_2 += d2 * d2;
    }
    stats[8] = sum_d2 / 62.0f;                     /* mean 2nd diff */
    float mean_d2 = stats[8];
    stats[9] = sqrtf(fmaxf(0.0f, sum_d2_2 / 62.0f - mean_d2 * mean_d2)); /* std 2nd diff */

    /* Skewness and kurtosis (biased) */
    float m3 = 0.0f, m4 = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = xf[i] - mean;
        float d2 = d * d;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    m3 /= 64.0f; m4 /= 64.0f;
    float std3 = std * std * std;
    float std4 = std3 * std;
    stats[10] = (std3 > 1e-8f) ? m3 / std3 : 0.0f;
    stats[11] = (std4 > 1e-8f) ? m4 / std4 - 3.0f : -3.0f;

    /* FFT magnitudes for bins 1,2,3 and high-freq energy (bins 10..32)
     * Real DFT: X[k] = sum_{n=0}^{63} x[n] * exp(-2j*pi*k*n/64)
     * We only need |X[1]|, |X[2]|, |X[3]|, and sum_{k=10}^{32} |X[k]|^2.
     * Use symmetry: for real input, X[64-k] = conj(X[k]). Bins 0..32.
     * |X[k]|^2 = (sum x[n]cos)^2 + (sum x[n]sin)^2.
     * Precompute cos/sin tables for k=1,2,3,10..32. */
    static const float cos_tbl[33][64] = {{0}}; /* dummy, will be filled at runtime once */
    static const float sin_tbl[33][64] = {{0}};
    static int tables_ready = 0;
    if (!tables_ready) {
        /* This runs once on first call; not thread-safe but we're single-threaded. */
        for (int k = 0; k <= 32; k++) {
            for (int n = 0; n < 64; n++) {
                float ang = -2.0f * 3.14159265358979323846f * k * n / 64.0f;
                ((float(*)[64])cos_tbl)[k][n] = cosf(ang);
                ((float(*)[64])sin_tbl)[k][n] = sinf(ang);
            }
        }
        tables_ready = 1;
    }
    float mag1 = 0.0f, mag2 = 0.0f, mag3 = 0.0f, hf_energy = 0.0f;
    for (int k = 1; k <= 3; k++) {
        float re = 0.0f, im = 0.0f;
        for (int n = 0; n < 64; n++) {
            re += xf[n] * ((float(*)[64])cos_tbl)[k][n];
            im += xf[n] * ((float(*)[64])sin_tbl)[k][n];
        }
        float mag = sqrtf(re * re + im * im);
        if (k == 1) mag1 = mag;
        else if (k == 2) mag2 = mag;
        else mag3 = mag;
    }
    for (int k = 10; k <= 32; k++) {
        float re = 0.0f, im = 0.0f;
        for (int n = 0; n < 64; n++) {
            re += xf[n] * ((float(*)[64])cos_tbl)[k][n];
            im += xf[n] * ((float(*)[64])sin_tbl)[k][n];
        }
        hf_energy += re * re + im * im;
    }
    stats[12] = mag1;
    stats[13] = mag2;
    stats[14] = mag3;
    stats[15] = hf_energy;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x53544154 || hd[1] != 1 || hd[2] != 16 || hd[3] != 16 || hd[4] != 2) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    int n_stats = hd[2], H = hd[3], C = hd[4];
    long expected = 20 + (long)n_stats * H * 4 + H * 4 + (long)H * C * 4 + C * 4 + n_stats * 4 * 2;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *W1 = (const float *)(wb + 20);
    const float *b1 = W1 + n_stats * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + H * C;
    const float *mu = b2 + C;
    const float *sd = mu + n_stats;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float stats[16], z[16], h[16], scores[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_stats(xi, stats);
        /* Standardize */
        for (int j = 0; j < n_stats; j++) z[j] = (stats[j] - mu[j]) / sd[j];
        /* Layer 1: z (16) -> h (16) ReLU */
        for (int u = 0; u < H; u++) {
            float acc = b1[u];
            for (int j = 0; j < n_stats; j++) acc += z[j] * W1[j * H + u];
            h[u] = acc > 0.0f ? acc : 0.0f;
        }
        /* Layer 2: h (16) -> scores (2) */
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int u = 0; u < H; u++) acc += h[u] * W2[u * C + c];
            scores[c] = acc;
        }
        out_byte = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```