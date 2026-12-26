```hypothesis
Family: anomlin-mlp — a hand-crafted temporal-feature model for anomaly windows. From each 64-byte window
(dequantized to floats) I build a 139-dim feature vector: the raw samples, the centered second difference
(single-sample spikes produce huge second differences but barely move a linear raw-pixel model), and 11 scalars
(first/second-half mean gap for level shifts, window std, max/mean |d2|, DFT magnitudes at 1–4 cycles/window plus
the out-of-band energy fraction and magnitude ratios for frequency changes). A small ReLU MLP (H=32) on these
standardized features, trained with Adam, should separate all three injected anomaly types far better than a raw
pixel-linear model, because each anomaly type has an explicit, low-noise feature. Cost stays low: ~2k flops for
features + 139*32 MACs, i.e. well under anomfeat's 8789 instr/item and near label-linear's 2394. Failure mode:
if the generator's anomalies are already linearly separable in raw bytes, gains will be within one standard error
of label-linear and the extra features only add cost; if the scalars mislead (e.g. benign frequency drift looks
like an anomaly), accuracy may even drop below linear.
```
```python
"""anomlin-mlp: hand-crafted temporal features + small ReLU MLP for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per window: raw dequantized samples (64), centered second differences (64), and scalars
[half-mean gap, std, max|d2|, mean|d2|, out-of-band energy fraction, |F1..F4|, |F2|/|F1|, |F3|/|F1|, |F4|/|F1|].
Weights: int32 magic 0x31464641, L, H, C; float32 mu[L], sd[L], W1[L][H], b1[H], W2[H][C], b2[C]."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, math, struct, sys

import numpy as np

H = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 500000, 150
MAGIC = 0x31464641  # 'AFF1'
NSC = 12
L = 64 + 64 + NSC


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = X.astype(np.float32) * (8.0 / 255.0) - 4.0
    d2 = np.empty_like(v)
    d2[:, 1:63] = v[:, 2:] - 2.0 * v[:, 1:63] + v[:, :62]
    d2[:, 0] = d2[:, 1]
    d2[:, 63] = d2[:, 62]
    i = np.arange(64, dtype=np.float64)
    ang = 2.0 * np.pi * np.outer(i, np.arange(1, 5)) / 64.0
    cs, sn = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    re, im = v @ cs, v @ sn
    M = np.sqrt(re * re + im * im) / 32.0
    E = (v * v).sum(1)
    frac = 1.0 - 2.0 * (re * re + im * im).sum(1) / np.maximum(E, 1e-9)
    hm = v[:, :32].mean(1) - v[:, 32:].mean(1)
    sd = v.std(1)
    mx = np.abs(d2).max(1)
    mad = np.abs(d2).mean(1)
    eps = np.float32(1e-6)
    scal = np.stack([hm, sd, mx, mad, frac,
                     M[:, 0], M[:, 1], M[:, 2], M[:, 3],
                     M[:, 1] / (M[:, 0] + eps), M[:, 2] / (M[:, 0] + eps), M[:, 3] / (M[:, 0] + eps)], axis=1)
    return np.concatenate([v, d2, scal.astype(np.float32)], axis=1).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    recs = records(sys.argv[2])
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    mu = F.mean(0).astype(np.float32)
    sg = F.std(0).astype(np.float32)
    sg[sg == 0] = 1.0
    Z = (F - mu) / sg
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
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

            def sgf(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            a = z @ W1 + b1
            h = np.maximum(a, 0)
            g = sgf(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, vv = state[i]
                m *= 0.9
                m += 0.1 * gr
                vv *= 0.999
                vv += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, L, H, C)
    out += mu.astype("<f4").tobytes() + sg.astype("<f4").tobytes()
    out += params[0].astype("<f4").tobytes() + params[1].astype("<f4").tobytes()
    out += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* anomlin-mlp infer: ./infer weights.bin in.rec N
 * Recomputes the same temporal features as train.py on each 64-byte record, standardizes with the stored
 * mean/scale, runs the ReLU MLP, writes one class byte per record. Format: see train.py. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NSC 12
#define LMAX 256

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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4];
    memcpy(hd, wb, 16);
    if (hd[0] != 0x31464641) { fprintf(stderr, "bad magic\n"); return 3; }
    int L = hd[1], H = hd[2], C = hd[3];
    if (L != 64 + 64 + NSC || H < 1 || H > 4096 || C != 2 ||
        nw != 16L + 4L * (2L * L + (long)L * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + L;
    const float *W1 = sd + L;
    const float *b1 = W1 + (long)L * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    /* fixed cos/sin tables for k = 1..4 cycles over 64 samples */
    float cs[64][4], sn[64][4];
    for (int i = 0; i < 64; i++)
        for (int kk = 1; kk <= 4; kk++) {
            float a = (float)(2.0 * M_PI * kk * i / 64.0);
            cs[i][kk - 1] = cosf(a); sn[i][kk - 1] = sinf(a);
        }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float v[64], d2[64], F[LMAX], hid[4096], sc[2];
    for (long r = 0; r < N; r++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", r, k); return 3; }
        for (int i = 0; i < 64; i++) v[i] = xi[i] * (8.0f / 255.0f) - 4.0f;
        d2[0] = d2[1]; d2[63] = d2[62];
        for (int i = 1; i < 63; i++) d2[i] = v[i + 1] - 2.0f * v[i] + v[i - 1];
        float hm = 0.0f, m2 = 0.0f, mx = 0.0f, mad = 0.0f, E = 0.0f;
        float re[4] = {0}, im[4] = {0};
        for (int i = 0; i < 32; i++) hm += v[i];
        for (int i = 32; i < 64; i++) hm -= v[i];
        hm /= 32.0f;
        for (int i = 0; i < 64; i++) {
            m2 += v[i] * v[i];
            E += v[i] * v[i];
            float ad = fabsf(d2[i]);
            if (ad > mx) mx = ad;
            mad += ad;
            for (int kk = 0; kk < 4; kk++) { re[kk] += v[i] * cs[i][kk]; im[kk] += v[i] * sn[i][kk]; }
        }
        m2 /= 64.0f;
        float sdv = sqrtf(m2 - (E / 64.0f) * (E / 64.0f) > 0.0f ? m2 - (E / 64.0f) * (E / 64.0f) : 0.0f);
        mad /= 64.0f;
        float harm = 0.0f, M[4];
        for (int kk = 0; kk < 4; kk++) { M[kk] = sqrtf(re[kk] * re[kk] + im[kk] * im[kk]) / 32.0f; harm += 2.0f * (re[kk] * re[kk] + im[kk] * im[kk]); }
        float frac = 1.0f - harm / (E > 1e-9f ? E : 1e-9f);
        if (frac < 0.0f) frac = 0.0f;
        const float scal[NSC] = {hm, sdv, mx, mad, frac,
                                 M[0], M[1], M[2], M[3],
                                 M[1] / (M[0] + 1e-6f), M[2] / (M[0] + 1e-6f), M[3] / (M[0] + 1e-6f)};
        for (int i = 0; i < 64; i++) F[i] = v[i];
        for (int i = 0; i < 64; i++) F[64 + i] = d2[i];
        for (int i = 0; i < NSC; i++) F[128 + i] = scal[i];
        for (int i = 0; i < L; i++) F[i] = (F[i] - mu[i]) / sd[i];
        for (int h = 0; h < H; h++) {
            float a = b1[h];
            const float *w = W1 + (long)h;
            for (int i = 0; i < L; i++) a += F[i] * w[(long)i * H];
            hid[h] = a > 0.0f ? a : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float a = b2[c];
            for (int h = 0; h < H; h++) a += hid[h] * W2[(long)h * C + c];
            sc[c] = a;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```