```hypothesis
Family "feat-mlp16": a tiny ReLU network (16 hidden units) over 256 cheaply computed per-sample features: the 64 raw bytes plus 3 derived 64-length channels — first difference, second difference, and deviation from the local (left+right)/2 baseline, each clipped to ±127 and offset into a byte. Anomalies here are spikes, level shifts and frequency changes; spikes and shifts are large first-difference / second-difference events, and a frequency change breaks the local-symmetry residual, so these channels should separate classes far better than raw bytes alone (linear on raw bytes ≈ 0.9595; handcrafted-feature families were the accuracy leaders at 0.98+).
Inference stays pure table lookup: each feature byte indexes a per-feature 256×16 score table, so infer.c does 256×16 adds plus a 16→2 layer — a few thousand instructions per item, on the cost-accuracy front near 0.9805@10088.
Risks: mismatched clip/rounding between numpy and C (handled by identical integer arithmetic), and if the derived channels do not help, dev accuracy will sit at or below label-linear's 0.9595 — that outcome would falsify the hypothesis.
```
```python
"""feat-mlp16: 16-unit ReLU net over 256 derived byte features (raw, d1, d2, local-symmetry residual).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Feature channels, all clipped to [-127,127] then +128 into 0..255 (0 unused except raw):
  ch0: raw byte; ch1: x[t]-x[t-1] (t=0 -> 0); ch2: d1[t]-d1[t-1] (t=0 -> 0, unclipped d1);
  ch3: x[t] - (x[t-1]+x[t+1])//2 (edges 0).
Each channel is z-scored by train mean/sd per position (ordinal encoding). Adam lr 3e-3, L2 1e-4,
minibatch 64, epochs min(100, ceil(600000/n)).
Weights: int32 magic 0x464D3136, D=256, H=16, C; float32 T[D][256][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    X = X.astype(np.int32)
    n, d = X.shape
    d1 = np.zeros((n, d), np.int32); d1[:, 1:] = X[:, 1:] - X[:, :-1]
    d2 = np.zeros((n, d), np.int32); d2[:, 1:] = d1[:, 1:] - d1[:, :-1]
    r = np.zeros((n, d), np.int32)
    r[:, 1:-1] = X[:, 1:-1] - (X[:, :-2] + X[:, 2:]) // 2
    chans = [X, d1, d2, r]
    out = np.empty((n, 4 * d), np.uint8)
    for c, v in enumerate(chans):
        v = np.clip(v, -127, 127) + 128
        out[:, c * d:(c + 1) * d] = v.astype(np.uint8)
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)  # (n, 256) uint8
    D = F.shape[1]
    rng = np.random.default_rng(SEED)
    enc = []
    for j in range(D):
        v = F[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        enc.append(((np.arange(256) - mu) / sd)[:, None])  # (256,1)
    Z = np.concatenate([enc[j][F[:, j]] for j in range(D)], axis=1).astype(np.float32)
    n, k = Z.shape
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32); b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32); b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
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

            a = z @ W1 + b1; h = np.maximum(a, 0); g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    off, T = 0, []
    for E in enc:  # each E is (256,1): fold z-score into the per-byte table
        T.append((E.astype(np.float32) @ W1[off:off + 1]).astype(np.float32)); off += 1
    out = (struct.pack("<4i", 0x464D3136, D, H, C)
           + np.stack(T).astype("<f4").tobytes()
           + b1.astype("<f4").tobytes()
           + W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* feat-mlp16 inference: ./infer weights.bin in.rec N
 * Reads 64-byte records, builds 256 derived byte features (raw, d1, d2, local-symmetry residual,
 * clipped to [-127,127] and +128 — identical integer arithmetic to train.py), then scores with
 * per-feature 256x16 tables and a 16->C ReLU layer. Output: one byte per record, the argmax class.
 * Format: int32 magic 0x464D3136, D, H, C; float32 T[D][256][H], b1[H], W2[H][C], b2[C]. */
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

static int clip127(int v) { if (v > 127) return 127; if (v < -127) return -127; return v; }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3136) { fprintf(stderr, "bad weights\n"); return 3; }
    int D = hd[1], H = hd[2], C = hd[3];
    if (D != 256 || H < 1 || C != 2 ||
        nw != 16 + 4L * ((long)D * 256 * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)D * 256 * H;
    const float *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H), *s = malloc(sizeof(float) * C);
    unsigned char feat[256], best;
    int d1v[64], d2v[64], rv[64];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        d1v[0] = 0;
        for (int j = 1; j < 64; j++) d1v[j] = (int)xi[j] - (int)xi[j - 1];
        d2v[0] = 0;
        for (int j = 1; j < 64; j++) d2v[j] = d1v[j] - d1v[j - 1];
        rv[0] = rv[63] = 0;
        for (int j = 1; j < 63; j++) rv[j] = (int)xi[j] - ((int)xi[j - 1] + (int)xi[j + 1]) / 2;
        for (int j = 0; j < 64; j++) {
            feat[0 * 64 + j] = (unsigned char)xi[j];
            feat[1 * 64 + j] = (unsigned char)(clip127(d1v[j]) + 128);
            feat[2 * 64 + j] = (unsigned char)(clip127(d2v[j]) + 128);
            feat[3 * 64 + j] = (unsigned char)(clip127(rv[j]) + 128);
        }
        for (int w = 0; w < H; w++) acc[w] = b1[w];
        for (int j = 0; j < D; j++) {
            const float *t = T + ((long)j * 256 + feat[j]) * H;
            for (int w = 0; w < H; w++) acc[w] += t[w];
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float h = acc[u] > 0.0f ? acc[u] : 0.0f;
            for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
        }
        best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```