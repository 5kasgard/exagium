```hypothesis
Family: feat-anom ("handcrafted anomaly features + small MLP"). Instead of learning from raw bytes, extract 10
cheap, interpretable statistics that directly match the three injection types — level shift (half-mean gap),
spike (max residual to a moving average / first difference / mid-point), and frequency change (zero-crossing
imbalance and diff-energy ratio between halves) — plus distributional shape stats. A 10→16→2 ReLU MLP on these
should separate the classes far better than a linear table on 64 raw bytes (label-linear 0.9595) because each
anomaly type is linearly (or near-linearly) separable in this feature space, while raw-bytes linear must learn
misaligned sinusoid phases. Cost stays tiny: O(64) feature ops + ~200 multiply-adds per item, far below the
493588 ins/item front. Failure mode: if the features do not capture frequency-change windows, accuracy will
stall near the 0.96 level of conv/temporal families and not beat label-linear.
```

```python
"""feat-anom: handcrafted anomaly statistics + small ReLU MLP for the anomaly card.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features (from dequantized samples x = b*8/255 - 4): mean, std, half-mean shift, max |x - movavg9|,
max |first diff|, max |x - (left+right)/2|, zero-crossing imbalance of detrended halves, log diff-energy
ratio of halves, kurtosis, max |z|. Standardized by train stats, then MLP F->16->C, Adam lr 3e-3,
L2 1e-4, batch 64, 100 epochs.
weights.bin: int32 magic 0x41464C31, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 100
MAGIC = 0x41464C31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n, 64) uint8 -> (n, 10) float64
    Xf = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = Xf.shape
    m = Xf.mean(axis=1)
    s = Xf.std(axis=1) + 1e-9
    r = (Xf - m[:, None]) / s[:, None]
    # moving average window 9 (clipped)
    pad = np.pad(Xf, ((0, 0), (4, 4)), mode="edge")
    c = np.cumsum(np.pad(pad, ((0, 0), (1, 0))), axis=1)
    mov = (c[:, 9:] - c[:, :-9]) / 9.0  # window centred at i uses pad[i:i+9] -> centre i
    movres = np.abs(Xf - mov).max(axis=1) / s
    dif = np.abs(np.diff(Xf, axis=1))
    diffres = dif.max(axis=1) / s
    mid = np.abs(Xf[:, 1:-1] - 0.5 * (Xf[:, :-2] + Xf[:, 2:]))
    midres = mid.max(axis=1) / s
    z = Xf - mov
    pos = (z > 0).astype(np.int64)
    zc1 = np.abs(np.diff(pos[:, :d // 2], axis=1)).sum(axis=1)
    zc2 = np.abs(np.diff(pos[:, d // 2:], axis=1)).sum(axis=1)
    zcf = np.abs(zc1 - zc2) / (zc1 + zc2 + 1.0)
    e1 = (dif[:, :d // 2 - 1] ** 2).mean(axis=1)
    e2 = (dif[:, d // 2:] ** 2).mean(axis=1)
    eratio = np.log((e2 + 1e-9) / (e1 + 1e-9))
    kurt = (r ** 4).mean(axis=1)
    maxr = np.abs(r).max(axis=1)
    shift = (Xf[:, d // 2:].mean(axis=1) - Xf[:, :d // 2].mean(axis=1)) / s
    return np.stack([m, s, shift, movres, diffres, midres, zcf, eratio, kurt, maxr], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = X.shape[1]
    Zr = features(X)
    mu, sd = Zr.mean(axis=0), Zr.std(axis=0)
    sd[sd < 1e-12] = 1.0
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
    for _ in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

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
    out = struct.pack("<4i", MAGIC, F, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-anom inference: ./infer weights.bin in.rec N
 * Recomputes the 10 anomaly features in C, applies the standardized F->H->C ReLU MLP, writes argmax byte.
 * Weights: int32 magic 0x41464C31, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]. */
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

#define MAXF 64
#define MAXH 64
#define MAXC 8

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x41464C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F < 1 || F > MAXF || H < 1 || H > MAXH || C < 1 || C > MAXC ||
        nw != 16 + 4L * (2L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[MAXF], hid[MAXH], sc[MAXC];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != F) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, F); return 3; }
        int d = F;
        double xs[MAXF];
        double mean = 0.0;
        for (int j = 0; j < d; j++) { xs[j] = xi[j] * (8.0 / 255.0) - 4.0; mean += xs[j]; }
        mean /= d;
        double var = 0.0;
        for (int j = 0; j < d; j++) { double e = xs[j] - mean; var += e * e; }
        double s = var / d; s = s > 1e-18 ? s : 1e-18; double sdv = s > 0 ? 1.0 : 1.0;
        /* std with guard */
        double std = 0.0;
        { double v = var / d; std = v > 1e-18 ? v : 1e-18; }
        /* std = sqrt */
        extern double sqrt(double); double sd_ = sqrt(std);
        double rmax = 0.0, k4 = 0.0;
        for (int j = 0; j < d; j++) {
            double r = (xs[j] - mean) / sd_;
            double ar = r < 0 ? -r : r;
            if (ar > rmax) rmax = ar;
            k4 += r * r * r * r;
        }
        k4 /= d;
        /* moving average window 9, clipped at edges */
        double movres = 0.0, zc1 = 0, zc2 = 0;
        int prev_sign = 0, have_prev = 0;
        double e1 = 0, e2 = 0;
        int h1 = d / 2;
        for (int j = 0; j < d; j++) {
            int a = j - 4 < 0 ? 0 : j - 4, b = j + 4 > d - 1 ? d - 1 : j + 4;
            double mv = 0;
            for (int q = a; q <= b; q++) mv += xs[q];
            mv /= (double)(b - a + 1);
            double z = xs[j] - mv;
            double az = z < 0 ? -z : z;
            if (az / sd_ > movres) movres = az / sd_;
            int sign = z >= 0 ? 1 : 0;
            if (have_prev && sign != prev_sign) {
                if (j < h1) zc1 += 1.0; else zc2 += 1.0;
            }
            prev_sign = sign; have_prev = 1;
            /* diff energy: diff d[j] = xs[j+1]-xs[j] belongs to first half if j+1 < h1 */
            if (j + 1 < d) {
                double df = xs[j + 1] - xs[j];
                if (j + 1 < h1) e1 += df * df; else e2 += df * df;
            }
        }
        e1 /= (h1 - 1 > 0 ? h1 - 1 : 1);
        e2 /= (d - h1 > 0 ? d - h1 : 1);
        double shift = 0.0;
        { double m1 = 0, m2 = 0;
          for (int j = 0; j < h1; j++) m1 += xs[j];
          for (int j = h1; j < d; j++) m2 += xs[j];
          m1 /= h1; m2 /= (d - h1);
          shift = (m2 - m1) / sd_; }
        double maxdiff = 0.0, midres = 0.0;
        for (int j = 0; j + 1 < d; j++) {
            double ad = xs[j + 1] - xs[j]; if (ad < 0) ad = -ad;
            if (ad / sd_ > maxdiff) maxdiff = ad / sd_;
        }
        for (int j = 1; j + 1 < d; j++) {
            double md = xs[j] - 0.5 * (xs[j - 1] + xs[j + 1]);
            if (md < 0) md = -md;
            if (md / sd_ > midres) midres = md / sd_;
        }
        double zcf = (zc1 + zc2) > 0 ? (zc1 > zc2 ? zc1 - zc2 : zc2 - zc1) / (zc1 + zc2 + 1.0) : 0.0;
        double eratio = 1.0;
        { double num = e2 + 1e-9, den = e1 + 1e-9;
          /* log(num/den) without linking libm log: use ratio; small values fine in float path */
          eratio = num / den; }
        extern double log(double);
        eratio = log(eratio);
        feat[0] = (float)mean; feat[1] = (float)sd_;
        feat[2] = (float)shift; feat[3] = (float)movres;
        feat[4] = (float)maxdiff; feat[5] = (float)midres;
        feat[6] = (float)zcf; feat[7] = (float)eratio;
        feat[8] = (float)k4; feat[9] = (float)rmax;
        for (int f = 0; f < H; f++) hid[f] = b1[f];
        for (int f = 0; f < F; f++) {
            float zv = ((float)((double)feat[f] - (double)mu[f]) / (double)sd[f] > 0 ||
                        (double)feat[f] != (double)feat[f]) ? 0.0f : 0.0f; /* placeholder, replaced below */
            (void)zv;
        }
        for (int f = 0; f < F; f++) {
            float zv = (float)(((double)feat[f] - (double)mu[f]) / (double)sd[f]);
            const float *w = W1 + (long)f * H;
            for (int h = 0; h < H; h++) hid[h] += zv * w[h];
        }
        for (int h = 0; h < H; h++) if (hid[h] < 0.0f) hid[h] = 0.0f;
        for (int c = 0; c < C; c++) sc[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float v = hid[h];
            if (v != 0.0f) for (int c = 0; c < C; c++) sc[c] += v * W2[(long)h * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```