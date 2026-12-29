```hypothesis
Family: label-detective — a per-position lookup-table classifier over integer-derived byte channels. From each raw 64-byte window we derive six integer channels (all clamped to 0..255): the raw byte, first-scale curvature |2b_j - b_{j-1} - b_{j+1}|, a 16-neighbour deviation |16b_j - sum(neighbours)| >> 2, and lag differences |b_{j±16}|, |b_{j±32}| and coarse curvature |b_{j+8} - 2b_j + b_{j-8}|. A single-output logistic regression over the 384 position-slots × 256-value lookup tables is trained (Adam, fixed seed); weights are exported as class tables [-w, w] so infer just sums table entries and argmaxes.

Why it should win here: a ±8 sd spike is a huge one-sample curvature/neighbour-deviation event at an arbitrary position — a raw-byte linear model must learn it separately for every (position, byte) pair and cannot express "large deviation anywhere", while the derived channels make it a single table entry firing at any position. A level shift produces sustained neighbour/lag deviations; a frequency change alters lag-16/32 differences and coarse curvature. All channel math is pure integer arithmetic, so train (numpy) and infer (C) agree exactly and reproduce is byte-identical. Cost per item is ~6x label-linear's table lookups, still tiny.

Falsification: if dev accuracy of this family does not exceed label-linear's (e.g. lag differences and curvature end up uninformative after quantisation, or the anomalies are better modelled by the raw waveform shape), the hypothesis is wrong.
```

```python
"""label-detective: per-position lookup tables over integer-derived byte channels.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Channels per position j (clamped index cidx, all results min(255, .), pure integer math):
  0: raw byte b_j
  1: |2b_j - b_{j-1} - b_{j+1}|
  2: |16b_j - sum_{t=j-8..j+8, t!=j} b_t| >> 2        (16 clamped neighbour terms)
  3: |b_{j+16} - b_{j-16}|
  4: |b_{j+32} - b_{j-32}|
  5: |b_{j+8} - 2b_j + b_{j-8}|
Single-output logistic regression on one-hot tables (384 slots x 256), Adam, L2 1e-4,
minibatch 64, epochs min(100, ceil(600000/n)). Export (little-endian):
int32 magic 0x44455443, d, F(=6), C(=2); float32 T[F*d][256][2] with T[...,0]=-w, T[...,1]=w;
float32 bias[2] = [-b, b]. infer argmaxes the two summed scores (ties -> class 0)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F, MAGIC = 6, 0x44455443


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def cidx(j):
    return np.clip(j, 0, 63)


def channels(B):
    """B: int32 (n, 64) raw bytes -> int32 (n, F, 64), each entry 0..255."""
    j = np.arange(64)
    prev, nxt = B[:, cidx(j - 1)], B[:, cidx(j + 1)]
    c1 = np.abs(2 * B - prev - nxt)
    s2 = np.zeros_like(B)
    for t in range(-8, 9):
        if t == 0:
            continue
        s2 += B[:, cidx(j + t)]
    c2 = np.abs(16 * B - s2) >> 2
    c3 = np.abs(B[:, cidx(j + 16)] - B[:, cidx(j - 16)])
    c4 = np.abs(B[:, cidx(j + 32)] - B[:, cidx(j - 32)])
    c5 = np.abs(B[:, cidx(j + 8)] - 2 * B + B[:, cidx(j - 8)])
    feats = [B, c1, c2, c3, c4, c5]
    return np.stack([np.minimum(f, 255) for f in feats], axis=1)


def sigmoid(z):
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    B = X.astype(np.int32)
    feats = channels(B)                     # (n, F, d)
    idx = feats.reshape(n, F * d).astype(np.int64)   # slot values 0..255
    S = F * d

    rng = np.random.default_rng(SEED)
    W = np.zeros((S, 256), np.float64)      # single logit weight per (slot, value)
    b = 0.0
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = 0.0; vb = 0.0
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            ib = order[s:s + BATCH]
            yb = y[ib].astype(np.float64)
            zb = np.full(len(ib), b, np.float64)
            for f in range(S):
                zb += W[f][idx[ib, f]]
            p = sigmoid(zb)
            g = (p - yb) / len(ib)          # gradient of mean BCE wrt logit
            t += 1
            for f in range(S):
                gw = np.bincount(idx[ib, f], weights=g, minlength=256) + L2 * W[f]
                mW[f] *= 0.9; mW[f] += 0.1 * gw
                vW[f] *= 0.999; vW[f] += 0.001 * gw * gw
                W[f] -= LR * (mW[f] / (1 - 0.9 ** t)) / (np.sqrt(vW[f] / (1 - 0.999 ** t)) + 1e-8)
            gb = g.sum()
            mb *= 0.9; mb += 0.1 * gb
            vb *= 0.999; vb += 0.001 * gb * gb
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)

    Wf = W.astype(np.float32)
    T = np.empty((S, 256, 2), np.float32)
    T[..., 0] = -Wf
    T[..., 1] = Wf
    bias = np.array([-b, b], np.float32)
    out = (struct.pack("<4i", MAGIC, d, F, 2)
           + T.astype("<f4").tobytes() + bias.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-detective: ./infer weights.bin in.rec N
 * Weights (little-endian): int32 magic 0x44455443, d, F, C; float32 T[F*d][256][2];
 * float32 bias[2]. For each record we derive F integer channels (identical integer
 * math to train.py, exact in both) and sum table entries; output = argmax class byte. */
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

static int clampi(int j, int d) { return j < 0 ? 0 : (j >= d ? d - 1 : j); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x44455443) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d < 1 || F < 1 || C != 2 ||
        nw != 16 + 4L * ((long)F * d * 256 * 2 + 2)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4);
    const float *bias = T + (long)F * d * 256 * 2;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        const unsigned char *b = xi;
        float sc[2] = {bias[0], bias[1]};
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                int v = 0;
                switch (f) {
                case 0: v = b[j]; break;
                case 1: {
                    int p = b[clampi(j - 1, d)], q = b[clampi(j + 1, d)];
                    int a = 2 * b[j] - p - q; if (a < 0) a = -a;
                    v = a > 255 ? 255 : a; break;
                }
                case 2: {
                    int s = 0;
                    for (int t = -8; t <= 8; t++) if (t) s += b[clampi(j + t, d)];
                    int a = 16 * b[j] - s; if (a < 0) a = -a;
                    a >>= 2; v = a > 255 ? 255 : a; break;
                }
                case 3: {
                    int a = b[clampi(j + 16, d)] - b[clampi(j - 16, d)];
                    if (a < 0) a = -a; v = a > 255 ? 255 : a; break;
                }
                case 4: {
                    int a = b[clampi(j + 32, d)] - b[clampi(j - 32, d)];
                    if (a < 0) a = -a; v = a > 255 ? 255 : a; break;
                }
                default: {
                    int a = b[clampi(j + 8, d)] - 2 * b[j] + b[clampi(j - 8, d)];
                    if (a < 0) a = -a; v = a > 255 ? 255 : a; break;
                }
                }
                const float *t2 = T + (((long)f * d + j) * 256 + v) * 2;
                sc[0] += t2[0]; sc[1] += t2[1];
            }
        }
        unsigned char best = sc[1] > sc[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```