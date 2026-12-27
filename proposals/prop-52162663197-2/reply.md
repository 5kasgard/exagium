```hypothesis
Family: label-delta-mlp — a table MLP over three derived channels per sample: raw byte, first difference, second
difference (both clipped to ±127 and re-quantized to 0..255), each with a per-(channel,position) lookup table feeding
one 32-unit ReLU layer. Sinusoid windows are smooth and slow-moving, so the base class is nearly constant in the
difference channels, while all three injected anomaly types leave strong signatures there: spikes give huge first and
second differences, level shifts give a sustained first-difference jump, and frequency changes give elevated
second-difference energy without large raw deviation. This should beat label-linear, which sees only raw bytes and
must learn the shape implicitly. Falsification: if dev accuracy of this family does not exceed the label-linear
number (or match it at lower per-item cost), the derived channels add nothing and the family should be dropped.
```

```python
"""label-delta-mlp: table MLP over raw, first-difference and second-difference channels.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Each of the 3 channels x 64 positions gets a 256-entry lookup table (z-scored values) feeding one ReLU hidden
layer (H=32), then a linear softmax head. Adam lr 3e-3, L2 1e-4, minibatch 64, epochs min(100, ceil(600000/n)).
Weights format: int32 magic 0x444C5431, d, CH, H, C; float32 T[CH][d][256][H], b1[H], W2[H][C], b2[C].
Channel c>0 value = clip(diff, -127, 127) + 128 (index 128 = no change)."""
import json, math, struct, sys

import numpy as np

H = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x444C5431


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def channels(X):
    xs = X.astype(np.int16)
    d1 = np.zeros_like(xs)
    d1[:, 1:] = xs[:, 1:] - xs[:, :-1]
    d2 = np.zeros_like(xs)
    d2[:, 1:] = d1[:, 1:] - d1[:, :-1]
    return [xs] + [np.clip(dd, -127, 127) + 128 for dd in (d1, d2)]


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    CH = 3
    chans = channels(X)
    rng = np.random.default_rng(SEED)

    # per (channel, position): z-score of the training values; feature matrix Z (n, CH*d)
    Z = np.empty((n, CH * d), np.float32)
    tables = np.empty((CH, d, 256), np.float64)
    for ch in range(CH):
        for j in range(d):
            v = chans[ch][:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            tbl = (np.arange(256) - mu) / sd
            tables[ch, j] = tbl
            Z[:, ch * d + j] = tbl[chans[ch][:, j]]
    k = Z.shape[1]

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
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # export tables: T[ch][j][val][w] = scale(val) * W1[col, w]
    T = np.empty((CH, d, 256, H), np.float32)
    for ch in range(CH):
        for j in range(d):
            T[ch, j] = tables[ch, j][:, None].astype(np.float32) * W1[ch * d + j][None, :]
    out = (struct.pack("<5i", MAGIC, d, CH, H, C)
           + T.astype("<f4").tobytes()
           + b1.astype("<f4").tobytes()
           + W2.astype("<f4").tobytes()
           + b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-delta-mlp inference: ./infer weights.bin in.rec N
 * Reads d-byte records, derives raw / first-diff / second-diff channels, looks up tables, one ReLU layer,
 * argmax over classes. Weights format: int32 magic 0x444C5431, d, CH, H, C; float32 T[CH][d][256][H],
 * b1[H], W2[H][C], b2[C]. Output: N records, each 4-byte length (1) + one class byte. */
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

static int clip127(int v) { return v < -127 ? -127 : (v > 127 ? 127 : v); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x444C5431) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], CH = hd[2], H = hd[3], C = hd[4];
    if (d < 1 || CH < 1 || CH > 8 || C < 1 || C > 256 ||
        nw != 20 + 4L * ((long)CH * d * 256 * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 5), *b1 = T + (long)CH * d * 256 * H;
    const float *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H), *s = malloc(sizeof(float) * C);
    unsigned char best;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < H; w++) acc[w] = b1[w];
        int prev = 0, prevd1 = 0;
        for (int j = 0; j < d; j++) {
            int c0 = xi[j];
            int d1 = 0, d2 = 0;
            if (j > 0) { d1 = clip127(c0 - prev); d2 = clip127(d1 - prevd1); }
            prevd1 = d1; prev = c0;
            int v[3]; v[0] = c0; v[1] = d1 + 128; v[2] = d2 + 128;
            for (int ch = 0; ch < CH; ch++) {
                const float *t = T + (((long)ch * d + j) * 256 + v[ch]) * H;
                for (int w = 0; w < H; w++) acc[w] += t[w];
            }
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