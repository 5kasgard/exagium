```hypothesis
Family: label-rawdiff-mlp — a small MLP over derived features: the 64 raw bytes plus 63 first
differences of consecutive samples (byte quantization of x[j+1]-x[j]). The three injected anomaly
types are all local-structure events: a spike gives a huge one-sample jump pair, a level shift gives
one large difference then a shifted baseline, a frequency change inflates differences along the
window. First differences make these events nearly linearly separable and let a small hidden layer
pick up "difference energy in a region" patterns, which raw bytes alone (label-linear/label-mlp16)
must learn through the z-scored table indirectly. Cost stays tiny: 127 table lookups + one 48-wide
hidden layer per item, far below any GBDT/KNN family. Failure mode: if anomalies are already fully
visible in raw bytes and the extra 63 features just add variance/noise, dev accuracy will not beat
label-linear (or drop); then the family is not worth keeping.
```
```python
"""label-rawdiff-mlp: MLP over raw bytes + first differences for fixed-length ordinal windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features per item of length d: d raw bytes (z-scored per column via 256-entry tables) and d-1
differences clip(x[j+1]-x[j], 0..255) (z-scored per column). H hidden ReLU units, softmax, Adam
lr 3e-3, L2 1e-4, minibatch 64, epochs min(100, ceil(600000/n)).
Weights: int32 magic 0x31464944 ('DIFA'), d, d-1, H, C; float32 Traw[d][256][W], Tdiff[d-1][256][W],
b1[W]; if H: float32 W2[H][C], b2[C] (W = H, or C for linear)."""
import json, math, struct, sys

import numpy as np

H = 48
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    nd = d - 1
    D = np.clip(X[:, 1:].astype(np.int16) - X[:, :-1].astype(np.int16), 0, 255).astype(np.uint8)
    rng = np.random.default_rng(SEED)

    def tables(M):
        T = []
        for j in range(M.shape[1]):
            v = M[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            T.append(((np.arange(256) - mu) / sd)[:, None])
        return T

    Traw, Tdiff = tables(X), tables(D)
    Z = np.concatenate([np.concatenate([T[X[:, j]] for j, T in enumerate(Traw)], axis=1),
                        np.concatenate([T[D[:, j]] for j, T in enumerate(Tdiff)], axis=1)],
                       axis=1).astype(np.float32)
    n, k = Z.shape
    if H:
        W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32); b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32); b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((k, C), np.float32); b1 = np.zeros(C, np.float32)
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True); P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            if H:
                a = z @ W1 + b1; h = np.maximum(a, 0); g = sg(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = sg(z @ W1 + b1)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    def export(Ts, off):
        out = []
        for T in Ts:
            w = T[0].shape[1]
            block = np.zeros((len(T), 256, w), np.float32)
            for j, tt in enumerate(T):
                block[j] = (tt.astype(np.float32) @ W1[off:off + tt.shape[1]])
                off += tt.shape[1]
            out.append(block)
        return off, out

    off, blocks = export([Traw, Tdiff], 0)
    out = struct.pack("<5i", 0x31464944, d, nd, H, C)
    out += b"".join(b.astype("<f4").tobytes() for b in blocks)
    out += b1.astype("<f4").tobytes()
    if H:
        out += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rawdiff-mlp inference: ./infer weights.bin in.rec N
 * Input records are d bytes; features are the d raw bytes and the d-1 differences
 * clip(x[j+1]-x[j],0,255), each mapped through a 256-entry table of length W, then
 * (optionally) one ReLU hidden layer to C classes. Output: one byte, the argmax class.
 * Format: int32 magic 0x31464944, d, nd, H, C; float32 Traw[d][256][W], Tdiff[nd][256][W],
 * b1[W]; if H: float32 W2[H][C], b2[C]. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x31464944) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d = hd[1], nd = hd[2], H = hd[3], C = hd[4], W = H ? H : C;
    if (d < 2 || nd != d - 1 || C < 1 || C > 256 ||
        nw != 20 + 4L * ((long)d * 256 * W + (long)nd * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *Traw = (const float *)(hd + 5), *Tdiff = Traw + (long)d * 256 * W;
    const float *b1 = Tdiff + (long)nd * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * (W > C ? W : C));
    unsigned char *rec = malloc(d ? (size_t)d : 1);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(rec, xi, (size_t)d);
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = Traw + ((long)j * 256 + rec[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        for (int j = 0; j < nd; j++) {
            int dv = (int)rec[j + 1] - (int)rec[j];
            if (dv < 0) dv = 0; if (dv > 255) dv = 255;
            const float *t = Tdiff + ((long)j * 256 + dv) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            float s[256];
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```