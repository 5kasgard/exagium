```hypothesis
Family: block-statistics + small MLP ("blockstat-mlp"). Each 64-byte window is reduced to 38 cheap,
deterministic features: per 8-sample block (8 blocks) mean, population std, range, and max |successive
difference|, plus window-level mean, std, lag-1 autocorr of diffs, max deviation from median, sign-change
count of diffs, and mean |diff|. The three injected anomaly types all concentrate in these statistics:
spikes blow up block range/max-diff, level shifts split block means, frequency changes shift block std and
autocorr. A z-scored 38->16 ReLU MLP on top should reach ~0.98 dev (near feat-mlp's 0.986) at a few
thousand instructions per item — cheaper than label-linear's 64x256 table walk is comparable, but accuracy
should be much higher than its ~0.95 byte-wise model since features denoise. Failure mode: if the dev
accuracy is near the 0.9052 majority floor or below label-linear, the feature set is missing the anomaly
signature and the family should be dropped.
```

```python
"""Block-statistics + small ReLU MLP for byte-window label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (38 for 64-byte windows): per 8-sample block: mean, std, max-min, max |diff within block|;
window: mean, std, lag-1 autocorr of diffs, max |x - median|, sign-change count of diffs, mean |diff|.
Z-scored, then H hidden ReLU units (H = 16) with softmax. Adam lr 3e-3, L2 1e-4, batch 64.
Weights: int32 magic 0x31534B42 ("BKS1"), F, H, C; float32 mu[F], inv_sd[F], W1[F][H or C], b1[H or C];
if H: float32 W2[H][C], b2[C]."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, math, struct, sys

import numpy as np

NB = 8
H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 400000, 200
MAGIC = 0x31534B42


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = x.shape
    B = x.reshape(n, NB, d // NB)
    gd = np.diff(x, axis=1)
    bd = np.diff(B, axis=2)
    den = (gd * gd).sum(1)
    safe = np.where(den > 0, den, 1.0)
    ac = np.where(den > 0, (gd[:, :-1] * gd[:, 1:]).sum(1) / safe, 0.0)
    med = np.median(x, axis=1)
    cols = [B.mean(2), B.std(2), B.max(2) - B.min(2), np.abs(bd).max(2),
            x.mean(1)[:, None], x.std(1)[:, None], ac[:, None],
            np.abs(x - med[:, None]).max(1)[:, None],
            np.diff(np.signbit(gd), axis=1).sum(1)[:, None].astype(np.float64),
            np.abs(gd).mean(1)[:, None]]
    return np.concatenate(cols, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X[:1]).shape[1]
    Zr = features(X)
    mu = Zr.mean(0)
    sd = Zr.std(0)
    sd[sd == 0] = 1.0
    Z = ((Zr - mu) / sd).astype(np.float32)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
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
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<Iii i".replace(" ", ""), MAGIC, F, H, C)
    out += mu.astype("<f4").tobytes() + (1.0 / sd).astype("<f4").tobytes()
    out += params[0].astype("<f4").tobytes() + params[1].astype("<f4").tobytes()
    out += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Block-statistics + ReLU MLP for byte-window label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Weights: int32 magic 0x31534B42, F, H, C; float32 mu[F], inv[F], W1[F*(H?H:C)], b1[(H?H:C)];
 * if H: float32 W2[H*C], b2[C]. Features must match train.py exactly. */
#include <math.h>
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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void feats(const unsigned char *rec, int d, float *f) {
    double x[512];
    if (d > 512) { fprintf(stderr, "record too long\n"); exit(3); }
    for (int j = 0; j < d; j++) x[j] = rec[j] * (8.0 / 255.0) - 4.0;
    int NB = 8, bl = d / NB, o = 0;
    for (int b = 0; b < NB; b++) {
        double m = 0, mn = 1e30, mx = -1e30, mad = 0;
        for (int i = 0; i < bl; i++) {
            double v = x[b * bl + i];
            m += v; if (v < mn) mn = v; if (v > mx) mx = v;
        }
        m /= bl;
        double var = 0;
        for (int i = 0; i < bl; i++) {
            double v = x[b * bl + i] - m; var += v * v;
            if (i) { double dd = fabs(x[b * bl + i] - x[b * bl + i - 1]); if (dd > mad) mad = dd; }
        }
        f[o++] = (float)m;
        f[o++] = (float)sqrt(var / bl);
        f[o++] = (float)(mx - mn);
        f[o++] = (float)mad;
    }
    double gm = 0, gs = 0, mad = 0, meanad = 0, sc = 0;
    double gd[511];
    for (int j = 0; j < d; j++) gm += x[j];
    gm /= d;
    for (int j = 0; j < d; j++) { double v = x[j] - gm; gs += v * v; }
    gs = sqrt(gs / d);
    int ng = d - 1;
    for (int j = 0; j < ng; j++) gd[j] = x[j + 1] - x[j];
    double den = 0, num = 0;
    for (int j = 0; j < ng; j++) { den += gd[j] * gd[j]; meanad += fabs(gd[j]); }
    meanad /= ng;
    for (int j = 0; j + 1 < ng; j++) num += gd[j] * gd[j + 1];
    double ac = den > 0 ? num / den : 0.0;
    double *srt = malloc(sizeof(double) * d);
    memcpy(srt, x, sizeof(double) * d);
    qsort(srt, d, sizeof(double), cmpd);
    double med = (d % 2) ? srt[d / 2] : (srt[d / 2 - 1] + srt[d / 2]) / 2.0;
    free(srt);
    for (int j = 0; j < d; j++) { double v = fabs(x[j] - med); if (v > mad) mad = v; }
    for (int j = 0; j + 1 < ng; j++) if ((gd[j] < 0) != (gd[j + 1] < 0)) sc += 1;
    f[o++] = (float)gm; f[o++] = (float)gs; f[o++] = (float)ac;
    f[o++] = (float)mad; f[o++] = (float)sc; f[o++] = (float)meanad;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t mg, F, H, C;
    memcpy(&mg, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&H, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (mg != 0x31534B42 || F < 1 || F > 4096 || H < 0 || H > 4096 || C < 1 || C > 256) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    int W = H ? H : C;
    long want = 16L + 8L * F + 4L * ((long)F * W + W + (H ? (long)H * C + C : 0));
    if (nw != want) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16), *inv = mu + F;
    const float *W1 = inv + F, *b1 = W1 + (long)F * W;
    const float *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *ft = malloc(sizeof(float) * F);
    float *acc = malloc(sizeof(float) * (W > C ? W : C));
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k <= 0 || (int)k % 8 != 0 || (int)k > 512) {
            fprintf(stderr, "item %ld has unsupported length %u\n", i, k); return 3;
        }
        feats(xi, (int)k, ft);
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < F; j++) {
            double z = ((double)ft[j] - (double)mu[j]) * (double)inv[j];
            const float *wr = W1 + (long)j * W;
            for (int w = 0; w < W; w++) acc[w] += (float)(z * (double)wr[w]);
        }
        const float *sc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                double h = acc[u] > 0.0f ? acc[u] : 0.0f;
                if (h == 0.0) continue;
                for (int c = 0; c < C; c++) s[c] += (float)(h * (double)W2[(long)u * C + c]);
            }
            sc = s;
        } else sc = acc;
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```