```hypothesis
Family: label-afeat-mlp — a tiny hand-crafted anomaly-feature MLP. Instead of per-byte lookup tables (label-linear), compute 12 interpretable window statistics in C: spike energy (max/mean/top-4 of |2nd difference|, max |3rd difference|, fraction of |d2| over threshold), level shift (mean of last half minus first half, skewness), frequency change (lag-1 autocorrelation of the two halves and of the whole window, mean |1st difference|), plus range and std. A 12-10-2 ReLU MLP then classifies. The injected anomalies (spike, level shift, frequency change) map directly onto these statistics, so a tiny classifier should beat the 64*256 linear table, and inference costs only ~600-1000 instructions/item (features ~64*6 ops + 12*10 + 10*2 mults), far below label-linear's cost. Failure mode: if the dev accuracy does not exceed label-linear (~0.96-0.98 band) or the features are dominated by noise, the hypothesis is refuted; a result below the majority floor would indicate a feature/train bug.
```
```python
"""label-afeat-mlp: hand-crafted anomaly features + small ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features (from the 64 raw bytes): max|d2|, mean|d1|, half-mean shift, std, r1(1st half)-r1(2nd half),
fraction |d2|>30, range, max|d3|, r1(whole), mean|d2|, mean of top-4 |d2|, skewness.
Weights file: int32 magic 0x41465031, F, H, C; float32 mu[F], sd[F], W1[F*H] row-major, b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 400000, 200
H = 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = X.astype(np.float64)                      # (n, 64)
    d1 = np.diff(v, axis=1)                       # (n, 63)
    d2 = np.diff(v, 2, axis=1)                    # (n, 62)
    d3 = np.diff(v, 3, axis=1)                    # (n, 61)
    a2 = np.abs(d2)
    mu = v.mean(axis=1)
    sd = v.std(axis=1) + 1e-9

    def r1(a):
        c = a - a.mean(axis=1, keepdims=True)
        num = (c[:, :-1] * c[:, 1:]).sum(axis=1)
        den = (c * c).sum(axis=1) + 1e-9
        return num / den

    s2 = np.sort(a2, axis=1)
    z = (v - mu[:, None]) / sd[:, None]
    return np.stack([
        a2.max(axis=1),
        np.abs(d1).mean(axis=1),
        v[:, 32:].mean(axis=1) - v[:, :32].mean(axis=1),
        sd,
        r1(v[:, :32]) - r1(v[:, 32:]),
        (a2 > 30.0).mean(axis=1),
        v.max(axis=1) - v.min(axis=1),
        np.abs(d3).max(axis=1),
        r1(v),
        a2.mean(axis=1),
        s2[:, -4:].mean(axis=1),
        (z ** 3).mean(axis=1),
    ], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = 12
    rng = np.random.default_rng(SEED)

    raw = features(X)                              # (n, F) float64
    fmu = raw.mean(axis=0)
    fsd = raw.std(axis=0)
    fsd[fsd < 1e-9] = 1.0
    Z = ((raw - fmu) / fsd).astype(np.float32)
    n = Z.shape[0]

    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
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
            zb, yy = Z[idx], y[idx]
            a = zb @ W1 + b1
            h = np.maximum(a, 0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [zb.T @ gh + L2 * W1, gh.sum(axis=0), h.T @ g + L2 * W2, g.sum(axis=0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", 0x41465031, F, H, C)
    out += fmu.astype("<f4").tobytes() + fsd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-afeat-mlp: ./infer weights.bin in.rec N
 * Weight format (train.py): int32 magic 0x41465031, F, H, C; float32 mu[F], sd[F],
 * W1[F*H] row-major, b1[H], W2[H*C], b2[C]. Output: one byte per record (argmax class). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static double r1(const double *a, int m) {
    double am = 0.0, num = 0.0, den = 0.0;
    for (int i = 0; i < m; i++) am += a[i];
    am /= m;
    for (int i = 0; i + 1 < m; i++) num += (a[i] - am) * (a[i + 1] - am);
    for (int i = 0; i < m; i++) den += (a[i] - am) * (a[i] - am);
    return num / (den + 1e-9);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    float *wf = (float *)slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic; memcpy(&magic, wf, 4);
    int F = (int)wf[1], H = (int)wf[2], C = (int)wf[3];
    if (magic != 0x41465031 || F < 1 || F > 64 || H < 1 || H > 256 || C < 1 || C > 256 ||
        nw != 16L + 4L * (2L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = wf + 4, *sd = mu + F, *W1 = sd + F, *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[64], d1[63], d2[62], d3[61];
    float feat[64], acc[256], s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) v[j] = xi[j];
        for (int j = 0; j < 63; j++) d1[j] = v[j + 1] - v[j];
        for (int j = 0; j < 62; j++) d2[j] = d1[j + 1] - d1[j];
        for (int j = 0; j < 61; j++) d3[j] = d2[j + 1] - d2[j];
        double mx2 = 0, sm2 = 0, sma2 = 0, sm1 = 0, mx3 = 0, cnt = 0;
        double top[4] = {0, 0, 0, 0};
        for (int j = 0; j < 62; j++) {
            double a = d2[j] < 0 ? -d2[j] : d2[j];
            if (a > mx2) mx2 = a;
            sma2 += a; sm2 += d2[j] * d2[j];
            if (a > 30.0) cnt += 1.0;
            for (int r = 0; r < 4; r++)
                if (a > top[r]) { double tmp = top[r]; top[r] = a; a = tmp; }
        }
        for (int j = 0; j < 63; j++) sm1 += d1[j] < 0 ? -d1[j] : d1[j];
        for (int j = 0; j < 61; j++) { double a = d3[j] < 0 ? -d3[j] : d3[j]; if (a > mx3) mx3 = a; }
        double mn = v[0], mx = v[0], smv = 0;
        for (int j = 0; j < 64; j++) { if (v[j] < mn) mn = v[j]; if (v[j] > mx) mx = v[j]; smv += v[j]; }
        double mean = smv / 64.0, va = 0, sk = 0;
        for (int j = 0; j < 64; j++) { double c = v[j] - mean; va += c * c; sk += c * c * c; }
        double sdv = 0;
        for (int j = 0; j < 64; j++) { double c = v[j] - mean; sdv += c * c; }
        sdv = sqrt(sdv / 64.0) + 1e-9;
        double h0 = 0, h1 = 0;
        for (int j = 0; j < 32; j++) { h0 += v[j]; h1 += v[j + 32]; }
        feat[0]  = (float)mx2;
        feat[1]  = (float)(sm1 / 63.0);
        feat[2]  = (float)(h1 / 32.0 - h0 / 32.0);
        feat[3]  = (float)sdv;
        feat[4]  = (float)(r1(v, 32) - r1(v + 32, 32));
        feat[5]  = (float)(cnt / 62.0);
        feat[6]  = (float)(mx - mn);
        feat[7]  = (float)mx3;
        feat[8]  = (float)r1(v, 64);
        feat[9]  = (float)(sma2 / 62.0);
        feat[10] = (float)((top[0] + top[1] + top[2] + top[3]) / 4.0);
        feat[11] = (float)((sk / 64.0) / (sdv * sdv * sdv));
        double accd[256];
        for (int u = 0; u < H; u++) accd[u] = b1[u];
        for (int j = 0; j < F; j++) {
            float z = (feat[j] - mu[j]) / (sd[j] != 0.0f ? sd[j] : 1.0f);
            const float *w = W1 + (long)j * H;
            for (int u = 0; u < H; u++) accd[u] += (double)z * w[u];
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float h = accd[u] > 0.0f ? (float)accd[u] : 0.0f;
            for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(wf); free(x);
    return 0;
}
```