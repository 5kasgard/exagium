```hypothesis
Family "anofeat-mlp": hand-crafted anomaly features (global/quarter stats, spike and step scores, per-half 8-frequency DFT powers, dominant-frequency indices, log spectral ratios) fed to a small ReLU MLP trained in numpy and exported as plain float32 weights.
The three injected anomaly types (spike, level shift, frequency change) are each directly captured by low-cost features: max z-deviation and max first difference for spikes, quarter-mean gaps for shifts, and half-window spectral ratios / dominant-frequency change for frequency changes. A linear model on raw bytes (label-linear) must learn these indirectly from lookup tables; explicit features should reach well above the 0.97 frontier at a few thousand instructions per item (one 64-point pass + 23x16x2 forward pass). If dev accuracy does not beat label-linear (or the ~0.98 feature frontier) at comparable or lower cost, the feature set is not separating the anomaly types and should be abandoned.
Risks already avoided: train.py writes exactly the byte layout infer.c validates (size check on magic/F/H/C), all buffers bounded, no broadcasting tricks, fixed seed, single-threaded numpy.
```

```python
"""anofeat-mlp: hand-crafted anomaly features + small ReLU MLP for the anomaly card.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1)
Weights: int32 magic 0x46454131, F=23, H, C; float32 mu[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C].
Features (in this exact order, mirrored in infer.c):
 0 gmean, 1 gstd, 2 maxdev=max|x-gmean|/gstd, 3 maxdiff=max|x[i+1]-x[i]|/gstd,
 4..7 quarter means - gmean, 8..11 quarter stds,
 12 dominant DFT freq (1..8) of first half (power/sumsq), 13 same for second half,
 14..21 log((P2_k+eps)/(P1_k+eps)) for k=1..8, 22 log(norm2/norm1)."""
import json, math, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 16, 3e-3, 1e-4, 64, 600000, 150
MAGIC, KF = 0x46454131, 8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = x.shape[0]
    gmean = x.mean(1)
    gstd = np.maximum(x.std(1), 1e-6)
    maxdev = np.abs(x - gmean[:, None]).max(1) / gstd
    maxdiff = np.abs(np.diff(x, axis=1)).max(1) / gstd
    q = x.reshape(n, 4, 16)
    qmean = q.mean(2) - gmean[:, None]
    qstd = q.std(2)
    s = 2.0 * math.pi * np.arange(32) / 32.0
    kk = np.arange(1, KF + 1)
    COS = np.cos(kk[:, None] * s[None, :])  # (K,32)
    SIN = np.sin(kk[:, None] * s[None, :])
    halves = x.reshape(n, 2, 32)
    norm = (halves ** 2).sum(2) + 1e-9  # (n,2)
    P1 = (halves[:, 0, :] @ COS.T) ** 2 + (halves[:, 0, :] @ SIN.T) ** 2
    P2 = (halves[:, 1, :] @ COS.T) ** 2 + (halves[:, 1, :] @ SIN.T) ** 2
    dom1 = (P1 / norm[:, 0:1]).argmax(1) + 1.0
    dom2 = (P2 / norm[:, 1:2]).argmax(1) + 1.0
    ratio = np.log((P2 + 1e-9) / (P1 + 1e-9))
    lr = np.log(norm[:, 1] / norm[:, 0])
    return np.column_stack([gmean, gstd, maxdev, maxdiff, qmean, qstd, dom1, dom2, ratio, lr])


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    nf = F.shape[1]
    mu = F.mean(0)
    sd = np.maximum(F.std(0), 1e-6)
    Z = ((F - mu) / sd).astype(np.float32)
    n = Z.shape[0]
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
            S = z @ W1 + b1
            hact = np.maximum(S, 0)
            gS = hact @ W2 + b2
            gS = gS - gS.max(axis=1, keepdims=True)
            P = np.exp(gS)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (S > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), hact.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, nf, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += params[0].astype("<f4").tobytes() + params[1].astype("<f4").tobytes()
    out += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anofeat-mlp: ./infer weights.bin in.rec N
 * Features are computed in double, exactly mirroring train.py, standardized with the stored
 * mu/sd, then a two-layer ReLU MLP. Output: one byte per record, the argmax class. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 23
#define KF 8
#define PI 3.14159265358979323846

static double COS[KF][32], SIN[KF][32];

static void init_tables(void) {
    for (int k = 1; k <= KF; k++)
        for (int s = 0; s < 32; s++) {
            double a = 2.0 * PI * k * s / 32.0;
            COS[k - 1][s] = cos(a);
            SIN[k - 1][s] = sin(a);
        }
}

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

static void features(const unsigned char *b, double *f) {
    double x[64], P1[KF], P2[KF];
    double gm = 0.0, gv = 0.0, maxdev = 0.0, maxdiff = 0.0;
    for (int i = 0; i < 64; i++) x[i] = (double)b[i] * (8.0 / 255.0) - 4.0;
    for (int i = 0; i < 64; i++) gm += x[i];
    gm /= 64.0;
    for (int i = 0; i < 64; i++) { double d = x[i] - gm; gv += d * d; }
    gv = sqrt(gv / 64.0);
    if (gv < 1e-6) gv = 1e-6;
    for (int i = 0; i < 64; i++) {
        double d = fabs(x[i] - gm) / gv;
        if (d > maxdev) maxdev = d;
        if (i < 63) {
            d = fabs(x[i + 1] - x[i]) / gv;
            if (d > maxdiff) maxdiff = d;
        }
    }
    f[0] = gm; f[1] = gv; f[2] = maxdev; f[3] = maxdiff;
    for (int q = 0; q < 4; q++) {
        double qm = 0.0, qv = 0.0;
        for (int i = 0; i < 16; i++) qm += x[q * 16 + i];
        qm /= 16.0;
        for (int i = 0; i < 16; i++) { double d = x[q * 16 + i] - qm; qv += d * d; }
        f[4 + q] = qm - gm;
        f[8 + q] = sqrt(qv / 16.0);
    }
    double nrm[2], dom[2];
    for (int hlf = 0; hlf < 2; hlf++) {
        double norm = 0.0;
        for (int s = 0; s < 32; s++) norm += x[hlf * 32 + s] * x[hlf * 32 + s];
        norm += 1e-9;
        nrm[hlf] = norm;
        double best = -1.0; dom[hlf] = 0.0;
        for (int k = 1; k <= KF; k++) {
            double Xk = 0.0, Yk = 0.0;
            for (int s = 0; s < 32; s++) {
                Xk += x[hlf * 32 + s] * COS[k - 1][s];
                Yk += x[hlf * 32 + s] * SIN[k - 1][s];
            }
            double p = Xk * Xk + Yk * Yk, pn = p / norm;
            if (hlf == 0) P1[k - 1] = p; else P2[k - 1] = p;
            if (pn > best) { best = pn; dom[hlf] = (double)k; }
        }
    }
    f[12] = dom[0]; f[13] = dom[1];
    for (int k = 0; k < KF; k++)
        f[14 + k] = log((P2[k] + 1e-9) / (P1[k] + 1e-9));
    f[22] = log(nrm[1] / nrm[0]);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    init_tables();
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46454131) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != NF || H < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + F;
    const float *W1 = sd + F;
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double feat[NF], z[NF];
    float *acc = malloc(sizeof(float) * H), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, feat);
        for (int j = 0; j < F; j++) z[j] = (feat[j] - (double)mu[j]) / (double)sd[j];
        for (int h = 0; h < H; h++) {
            double a = (double)b1[h];
            const float *w = W1 + h;
            for (int j = 0; j < F; j++) a += z[j] * (double)w[(long)j * H];
            acc[h] = a > 0.0 ? (float)a : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            double sc = (double)b2[c];
            for (int h = 0; h < H; h++) sc += (double)acc[h] * (double)W2[(long)h * C + c];
            s[c] = (float)sc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```