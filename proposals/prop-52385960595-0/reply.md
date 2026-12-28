```hypothesis
Family: "anofeat-mlp" — a fixed 15-dimensional physical feature extractor (level, spread, robust residual vs. a 10-neighbour smooth, |2nd difference| stats, best split-point mean shift, per-block zero-crossing spread, half-window residual autocorrelation change) fed to a tiny ReLU MLP (H=10).
Why: the three anomaly types (spike, level shift, frequency change) each map directly onto a small number of these statistics, so a low-capacity classifier on them should generalise far better than per-byte tables (label-linear), while inference costs a few hundred simple ops per 64-byte item — far below the 10088–493588 instr/item front.
Evidence against: if dev accuracy stays <= label-linear (~0.976) or the engineered features cannot separate the classes (train accuracy near majority), the family does not work; then richer temporal features or raw-input models would be needed instead.
```
```python
"""anofeat-mlp: 15 hand-crafted anomaly features + small ReLU MLP for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Weights: int32 magic 0x41464C31, F=15, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C].
Features are computed on raw byte values; matching implementation lives in infer.c."""
import json, math, struct, sys

import numpy as np

H = 10
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 15


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(Y):
    Y = Y.astype(np.float64)
    n = len(Y)
    f = np.zeros((n, F))
    f[:, 0] = Y.mean(1)
    f[:, 1] = Y.std(1)
    S = np.zeros_like(Y)
    cnt = np.zeros(64)
    for i in range(64):
        js = [j for j in range(max(0, i - 5), min(63, i + 5) + 1) if j != i]
        S[:, i] = Y[:, js].sum(1)
        cnt[i] = len(js)
    r = Y - S / cnt
    ar = np.abs(r)
    f[:, 2] = ar.mean(1)
    f[:, 3] = r.max(1)
    f[:, 4] = r.min(1)
    f[:, 5] = r.std(1)
    f[:, 6] = (ar > 30.0).sum(1)
    f[:, 7] = (ar > 80.0).sum(1)
    d2 = 2.0 * Y[:, 1:-1] - Y[:, :-2] - Y[:, 2:]
    f[:, 8] = np.abs(d2).max(1)
    f[:, 9] = np.abs(d2).mean(1)
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(Y, 1)], 1)
    ks = np.arange(8, 57)
    pre = cs[:, 8:57]
    tot = cs[:, 64]
    diffs = np.abs(pre / ks - (tot[:, None] - pre) / (64 - ks))
    f[:, 10] = diffs.max(1)
    f[:, 11] = diffs.argmax(1) / 48.0
    db = Y.reshape(n, 4, 16) - Y.reshape(n, 4, 16).mean(-1, keepdims=True)
    zc = (db[..., 1:] * db[..., :-1] < 0).sum(-1).astype(np.float64)
    f[:, 12] = zc.max(1) - zc.min(1)
    f[:, 13] = zc.std(1)

    def ac1(A):
        A0 = A - A.mean(1, keepdims=True)
        return (A0[:, 1:] * A0[:, :-1]).sum(1) / (31.0 * A0.var(1)[:, 0] + 1e-9)
    f[:, 14] = np.abs(ac1(r[:, :32]) - ac1(r[:, 32:]))
    return f


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Zr = feats(X)
    mu = Zr.mean(0)
    sd = Zr.std(0)
    sd[sd == 0] = 1.0
    Z = ((Zr - mu) / sd).astype(np.float32)
    n = len(Z)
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
        for s0 in range(0, n, BATCH):
            idx = order[s0:s0 + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W1 + b1
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            h = np.maximum(z @ W1 + b1, 0)
            gh = (g @ W2.T) * (h > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x41464C31, F, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* anofeat-mlp: ./infer weights.bin in.rec N
 * 15 hand-crafted features per 64-byte window (must match train.py), small ReLU MLP, argmax class.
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

static void features(const unsigned char *xb, float *f) {
    double y[64], cs[65], r[64];
    for (int i = 0; i < 64; i++) y[i] = (double)xb[i];
    cs[0] = 0.0;
    for (int i = 0; i < 64; i++) cs[i + 1] = cs[i] + y[i];
    double tot = cs[64];
    f[0] = (float)(tot / 64.0);
    double vm = 0.0;
    for (int i = 0; i < 64; i++) { double d = y[i] - f[0]; vm += d * d; }
    vm /= 64.0;
    f[1] = (float)vm; /* placeholder, fixed below */
    /* std (two-pass for accuracy) */
    {
        double s2 = 0.0;
        for (int i = 0; i < 64; i++) { double d = y[i] - tot / 64.0; s2 += d * d; }
        f[1] = (float)(s2 / 64.0);
        (void)vm;
    }
    for (int i = 0; i < 64; i++) {
        int a = i - 5 < 0 ? 0 : i - 5, b = i + 5 > 63 ? 63 : i + 5;
        double s = cs[b + 1] - cs[a] - y[i];
        int c = b - a; /* neighbours count (window minus centre) */
        r[i] = y[i] - s / (double)c;
    }
    double am = 0.0, armx = -1e30, armn = 1e30, arv = 0.0;
    int c30 = 0, c80 = 0;
    for (int i = 0; i < 64; i++) {
        double a = r[i] < 0 ? -r[i] : r[i];
        am += a; arv += a * a;
        if (r[i] > armx) armx = r[i];
        if (r[i] < armn) armn = r[i];
        if (a > 30.0) c30++;
        if (a > 80.0) c80++;
    }
    f[2] = (float)(am / 64.0);
    f[3] = (float)armx;
    f[4] = (float)armn;
    f[5] = (float)(arv / 64.0 - (am / 64.0) * (am / 64.0));
    f[6] = (float)c30;
    f[7] = (float)c80;
    double dm = 0.0, dmx = 0.0;
    for (int i = 1; i < 63; i++) {
        double d = 2.0 * y[i] - y[i - 1] - y[i + 1];
        if (d < 0) d = -d;
        dm += d;
        if (d > dmx) dmx = d;
    }
    f[8] = (float)dmx;
    f[9] = (float)(dm / 62.0);
    double lsbest = 0.0; int lsarg = 0;
    for (int k = 8; k <= 56; k++) {
        double d = cs[k] / (double)k - (tot - cs[k]) / (double)(64 - k);
        if (d < 0) d = -d;
        if (d > lsbest) { lsbest = d; lsarg = k - 8; }
    }
    f[10] = (float)lsbest;
    f[11] = (float)(lsarg / 48.0);
    double zc[4], zm = 0.0, zv = 0.0, zmn = 1e30, zmx = -1e30;
    for (int b = 0; b < 4; b++) {
        double bm = (cs[16 * (b + 1)] - cs[16 * b]) / 16.0;
        int z = 0;
        for (int i = 1; i < 16; i++) {
            double p = y[16 * b + i - 1] - bm, q = y[16 * b + i] - bm;
            if (p * q < 0) z++;
        }
        zc[b] = (double)z;
        zm += zc[b];
        if (zc[b] < zmn) zmn = zc[b];
        if (zc[b] > zmx) zmx = zc[b];
    }
    zm /= 4.0;
    for (int b = 0; b < 4; b++) { double d = zc[b] - zm; zv += d * d; }
    f[12] = (float)(zmx - zmn);
    f[13] = (float)(zv / 4.0);
    double a1[2];
    for (int h = 0; h < 2; h++) {
        double m = 0.0;
        for (int i = 0; i < 32; i++) m += r[32 * h + i];
        m /= 32.0;
        double v = 0.0, p = 0.0;
        for (int i = 0; i < 32; i++) { double d = r[32 * h + i] - m; v += d * d; }
        for (int i = 1; i < 32; i++) p += (r[32 * h + i] - m) * (r[32 * h + i - 1] - m);
        a1[h] = p / (31.0 * v + 1e-9);
    }
    { double d = a1[0] - a1[1]; if (d < 0) d = -d; f[14] = (float)d; }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4];
    memcpy(hd, wb, 16);
    if (hd[0] != 0x41464C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 15 || H < 1 || H > 256 || C != 2 ||
        nw != 16 + 4L * (2L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float f[15], hid[256], sc[2];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, f);
        for (int j = 0; j < F; j++) f[j] = (f[j] - mu[j]) / sd[j];
        for (int h = 0; h < H; h++) {
            double a = b1[h];
            for (int j = 0; j < F; j++) a += (double)f[j] * W1[(long)j * H + h];
            hid[h] = a > 0.0f ? a : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            double s = b2[c];
            for (int h = 0; h < H; h++) s += (double)hid[h] * W2[(long)h * C + c];
            sc[c] = (float)s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```