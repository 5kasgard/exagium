```hypothesis
Family: label-diff-mlp — a small MLP over derived time-series features (raw bytes z-scaled, first differences, second differences) for fixed-length ordinal byte windows.
Why: the three anomaly types are temporal shapes — an isolated spike and a level shift produce large first differences, a frequency change produces distinctive second-difference patterns — none of which a linear model on raw bytes can separate well (a frequency change keeps the same amplitude range, so raw-byte linears miss it). Differences give the ReLU layer easy, nearly linear-separable evidence. Exporting as per-value lookup tables (raw byte, delta, double-delta) keeps inference a few hundred k float adds per item, comparable to the linear family.
What would show it fails: dev accuracy at or below the label-linear score (and near the 0.9 majority floor) would mean the diff features carry no extra signal, or the 10% positives are too few for the extra capacity.
```
```python
"""label-diff-mlp: small MLP on raw bytes + first/second differences, for fixed-length ordinal byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 7, single thread)
Features per record: v[j] = (b[j]-127.5)/64, d1[j] = (b[j+1]-b[j])/64, d2[j] = (b[j+2]-2b[j+1]+b[j])/64.
One ReLU hidden layer (Adam, lr 3e-3, L2 1e-4, minibatch 64, epochs min(100, ceil(600000/n))), positives
up-weighted by the train neg/pos ratio. Exported as lookup tables so infer.c never sees dense matrices:
int32 magic 0x46494441, d, H, C; float32 T1[d][256][H], T2[d-1][511][H], T3[d-2][509][H], b1[H],
W2[H][C], b2[C]. T1[j][b] = W1[j,:]*(b-127.5)/64; T2[j][db+255] = W1[d+j,:]*db/64;
T3[j][dd+254] = W1[2d-1+j,:]*dd/64."""
import json, math, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 7, 48, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46494441


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = (X.astype(np.float64) - 127.5) / 64.0
    d1 = np.diff(X.astype(np.float64), axis=1) / 64.0
    d2 = np.diff(X.astype(np.float64), n=2, axis=1) / 64.0
    return np.concatenate([v, d1, d2], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    n, k = F.shape
    # class weights from train labels only (deterministic)
    npos = max(1, int((y == 1).sum())); nneg = int((y == 0).sum())
    wpos = min(10.0, nneg / npos)
    sw = np.where(y == 1, wpos, 1.0)

    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    F32 = F.astype(np.float32)
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, wz = F32[idx], y[idx], sw[idx]
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= wz
                return (P / wz.sum()).astype(np.float32)
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # export as per-value lookup tables
    bvals = np.arange(256, dtype=np.float64)
    db = np.arange(-255, 256, dtype=np.float64)
    dd = np.arange(-254, 255, dtype=np.float64)
    T1 = np.transpose(W1[:d][None, :, :] * (((bvals - 127.5) / 64.0)[:, None, None]), (1, 0, 2))
    T2 = np.transpose(W1[d:2 * d - 1][None, :, :] * (db / 64.0)[:, None, None], (1, 0, 2))
    T3 = np.transpose(W1[2 * d - 1:][None, :, :] * (dd / 64.0)[:, None, None], (1, 0, 2))
    out = struct.pack("<4i", MAGIC, d, H, C)
    out += T1.astype("<f4").tobytes() + T2.astype("<f4").tobytes() + T3.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes() + W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-diff-mlp inference: ./infer weights.bin in.rec N
 * Weights (see train.py): int32 magic 0x46494441, d, H, C; float32 T1[d][256][H], T2[d-1][511][H],
 * T3[d-2][509][H], b1[H], W2[H][C], b2[C]. Hidden pre-activation is the sum of three table lookups
 * (raw byte, delta, double delta) plus bias; then ReLU and a dense layer; argmax (first max wins). */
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
    if (nw < 16 || hd[0] != 0x46494441) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d < 3 || H < 1 || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    long n1 = (long)d * 256, n2 = (long)(d - 1) * 511, n3 = (long)(d - 2) * 509;
    if (nw != 16 + 4L * (n1 * H + n2 * H + n3 * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T1 = (const float *)(hd + 4), *T2 = T1 + n1 * H, *T3 = T2 + n2 * H;
    const float *b1 = T3 + n3 * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H), *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *b = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int h = 0; h < H; h++) acc[h] = b1[h];
        for (int j = 0; j < d; j++) {
            const float *t = T1 + ((long)j * 256 + b[j]) * H;
            for (int h = 0; h < H; h++) acc[h] += t[h];
        }
        for (int j = 0; j + 1 < d; j++) {
            int db = (int)b[j + 1] - (int)b[j]; /* -255..255 */
            const float *t = T2 + ((long)j * 511 + db + 255) * H;
            for (int h = 0; h < H; h++) acc[h] += t[h];
        }
        for (int j = 0; j + 2 < d; j++) {
            int dd = (int)b[j + 2] - 2 * (int)b[j + 1] + (int)b[j]; /* -254..254 */
            const float *t = T3 + ((long)j * 509 + dd + 254) * H;
            for (int h = 0; h < H; h++) acc[h] += t[h];
        }
        for (int c = 0; c < C; c++) sc[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float a = acc[h] > 0.0f ? acc[h] : 0.0f;
            if (a > 0.0f) for (int c = 0; c < C; c++) sc[c] += a * W2[(long)h * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```