```hypothesis
Family: anomaly-scores — an interpretable feature MLP. Both train.py and infer.c compute a fixed set of
19 hand-crafted anomaly statistics per 64-sample window (all on dequantized samples, normalized by window std):
max/mean absolute second differences (spikes), half-window and quarter-window mean shifts (level shifts),
first-difference mean shift, and per-frequency half-window amplitude comparisons plus full-window amplitudes
for k=1..8 (frequency changes). A small ReLU MLP (H=16) on the z-scored features is trained with Adam.
The generator injects exactly spike / level-shift / frequency-change anomalies, so a few well-chosen
statistics should separate classes almost linearly — far cheaper per item than raw-byte models (no 256-entry
table lookups per byte) and more targeted than learned conv filters, which historically plateau near 0.965.
If the injected anomalies are shaped differently than assumed (e.g. smooth ramps, not abrupt changes),
dev accuracy will stay near the majority floor 0.895 and this family fails.
```
```python
"""anomaly-scores: 19 hand-crafted anomaly statistics per 64-byte window + small ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features are computed identically in infer.c (double precision, then cast to float32).
weights.bin: int32 magic 0x414E4F31, F, H, C; float32 mu[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F31
D = 64


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    """X: uint8 (n, 64) -> float64 (n, F). Must mirror infer.c exactly."""
    s = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = s.shape[0]
    sd = s.std(axis=1) + 1e-9
    m = s.mean(axis=1, keepdims=True)
    r1 = np.diff(s, axis=1)            # (n, 63)
    r2 = np.diff(s, 2, axis=1)         # (n, 62)
    cols = [
        (np.abs(r2).max(axis=1) / sd)[:, None],
        (np.abs(r2).mean(axis=1) / sd)[:, None],
        (np.abs(r2[:, :31]).max(axis=1) / sd)[:, None],
        (np.abs(r2[:, 31:]).max(axis=1) / sd)[:, None],
        (np.abs(s[:, 32:].mean(axis=1) - s[:, :32].mean(axis=1)) / sd)[:, None],
        (np.abs(s[:, 48:].mean(axis=1) - s[:, 32:48].mean(axis=1)) / sd)[:, None],
        (np.abs(r1[:, 32:].mean(axis=1) - r1[:, :32].mean(axis=1)) / sd)[:, None],
        (np.abs(s - m).max(axis=1) / sd)[:, None],
        (np.abs(r1).max(axis=1) / sd)[:, None],
        (np.abs(r1).mean(axis=1) / sd)[:, None],
    ]
    i = np.arange(D, dtype=np.float64)
    ampd = np.zeros(n)
    for k in range(1, 9):
        c = np.cos(2.0 * np.pi * k * i / D)
        sn = np.sin(2.0 * np.pi * k * i / D)
        p1 = s[:, :32] @ c[:32]
        q1 = s[:, :32] @ sn[:32]
        p2 = s[:, 32:] @ c[32:]
        q2 = s[:, 32:] @ sn[32:]
        a1 = 2.0 * np.hypot(p1, q1) / 32.0
        a2 = 2.0 * np.hypot(p2, q2) / 32.0
        ampd = np.maximum(ampd, np.abs(a1 - a2) / sd)
        amps = 2.0 * np.hypot(s @ c, s @ sn) / 64.0
        cols.append(amps[:, None])
    cols.append(ampd[:, None])
    return np.hstack(cols)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == D
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X).astype(np.float64)
    n, nf = F.shape
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)

    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (nf, H)) * math.sqrt(6.0 / nf)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy = Z[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            a = z @ W1 + b1
            h = np.maximum(a, 0)
            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9
                m_ += 0.1 * gr
                v_ *= 0.999
                v_ += 0.001 * gr * gr
                p -= LR * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", MAGIC, nf, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* anomaly-scores: ./infer weights.bin in.rec N
 * Recomputes the 19 anomaly features (must mirror train.py), z-scores with stored mu/sd, then a
 * H-unit ReLU MLP; writes one class byte per record. Format: see train.py. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NK 8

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

static void compute_features(const unsigned char *xb, double *f) {
    double s[D], r1[D - 1], r2[D - 2];
    double mean = 0.0;
    for (int i = 0; i < D; i++) { s[i] = xb[i] * (8.0 / 255.0) - 4.0; mean += s[i]; }
    mean /= D;
    double var = 0.0;
    for (int i = 0; i < D; i++) var += (s[i] - mean) * (s[i] - mean);
    double sd = sqrt(var / D) + 1e-9;
    for (int i = 0; i < D - 1; i++) r1[i] = s[i + 1] - s[i];
    for (int i = 0; i < D - 2; i++) r2[i] = s[i + 2] - 2.0 * s[i + 1] + s[i];
    double a2max = 0, a2sum = 0, a2h1 = 0, a2h2 = 0;
    for (int i = 0; i < D - 2; i++) {
        double v = fabs(r2[i]); a2sum += v;
        if (v > a2max) a2max = v;
        if (i < 31) { if (v > a2h1) a2h1 = v; } else { if (v > a2h2) a2h2 = v; }
    }
    double m1 = 0, m2 = 0, m3 = 0, m4 = 0, rd1 = 0, rd2 = 0;
    for (int i = 0; i < 32; i++) { m1 += s[i]; rd1 += r1[i]; }
    for (int i = 32; i < 64; i++) { m2 += s[i]; rd2 += r1[i - 1]; }
    for (int i = 32; i < 48; i++) m3 += s[i];
    for (int i = 48; i < 64; i++) m4 += s[i];
    m1 /= 32; m2 /= 32; m3 /= 16; m4 /= 16; rd1 /= 32; rd2 /= 31;
    double amax = 0, r1max = 0, r1sum = 0;
    for (int i = 0; i < D; i++) { double v = fabs(s[i] - mean); if (v > amax) amax = v; }
    for (int i = 0; i < D - 1; i++) { double v = fabs(r1[i]); r1sum += v; if (v > r1max) r1max = v; }
    r1sum /= D - 1;
    f[0] = a2max / sd;
    f[1] = a2sum / (D - 2) / sd;
    f[2] = a2h1 / sd;
    f[3] = a2h2 / sd;
    f[4] = fabs(m2 - m1) / sd;
    f[5] = fabs(m4 - m3) / sd;
    f[6] = fabs(rd2 - rd1) / sd;
    f[7] = amax / sd;
    f[8] = r1max / sd;
    f[9] = r1sum / sd;
    double ampd = 0.0;
    for (int k = 1; k <= NK; k++) {
        double p1 = 0, q1 = 0, p2 = 0, q2 = 0, pf = 0, qf = 0;
        for (int i = 0; i < D; i++) {
            double c = cos(2.0 * M_PI * k * i / D), sn = sin(2.0 * M_PI * k * i / D);
            pf += s[i] * c; qf += s[i] * sn;
            if (i < 32) { p1 += s[i] * c; q1 += s[i] * sn; }
            else { p2 += s[i] * c; q2 += s[i] * sn; }
        }
        double a1 = 2.0 * hypot(p1, q1) / 32.0, a2 = 2.0 * hypot(p2, q2) / 32.0;
        if (fabs(a1 - a2) / sd > ampd) ampd = fabs(a1 - a2) / sd;
        f[9 + k] = 2.0 * hypot(pf, qf) / 64.0;
    }
    f[10 + NK] = ampd;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    if (N < 0) { fprintf(stderr, "bad N\n"); return 2; }
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd0, hdF, hdH, hdC;
    memcpy(&hd0, wb, 4); memcpy(&hdF, wb + 4, 4); memcpy(&hdH, wb + 8, 4); memcpy(&hdC, wb + 12, 4);
    int F = hdF, H = hdH, C = hdC;
    if (hd0 != 0x414E4F31 || F != 10 + NK || H < 1 || H > 4096 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16);
    const float *sdv = mu + F;
    const float *W1 = sdv + F;
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best = 0;
    double *f = malloc(sizeof(double) * F);
    float *h = malloc(sizeof(float) * H);
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        compute_features(xi, f);
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < F; j++)
                a += (float)((f[j] - (double)mu[j]) / (double)sdv[j]) * W1[(long)j * H + u];
            h[u] = a > 0.0f ? a : 0.0f;
        }
        for (int c = 0; c < C; c++) sc[c] = b2[c];
        for (int u = 0; u < H; u++)
            for (int c = 0; c < C; c++) sc[c] += h[u] * W2[(long)u * C + c];
        best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```