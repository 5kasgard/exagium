```hypothesis
Family: label-deriv — a small ReLU MLP trained on hand-crafted temporal-derivative features of the decoded
byte waveform, exported as plain float32 weights.
Why: the anomalies are local waveform events. A spike (+-8 sd) produces an extreme first/second difference;
a level shift (+6 sd) produces a sustained nonzero first difference; a frequency change alters second
differences (curvature ~ omega^2*s). Feeding z-scored samples plus scaled first and second differences
(3d-3 = 189 features) to a 64-unit ReLU layer makes these events nearly linearly separable, unlike the
per-byte table model which must learn temporal structure implicitly and cannot compare adjacent samples.
Failure signal: if dev accuracy of label-deriv is not above label-linear's (and the majority floor 0.895),
the derivative features are not capturing the injected anomaly types and the family should be dropped.
```

```python
"""Derivative-feature MLP for label tasks on fixed-size byte waveforms.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per item: z-scored samples s[j], first differences (s[j]-s[j-1])/2, second differences
(s[j]-2s[j-1]+s[j-2])/4 -> F = 3d-3 features. H hidden ReLU units, softmax, Adam lr 3e-3, L2 1e-4,
minibatch 64, epochs min(100, ceil(600000/n)).
Weights: int32 magic 0x44455631, d, H, C; float32 W1[F][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H_UNITS = 64
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x44455631


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    S = (X.astype(np.float64) - 127.5) / 31.875
    d1 = (S[:, 1:] - S[:, :-1]) * 0.5
    d2 = (S[:, 2:] - 2.0 * S[:, 1:-1] + S[:, :-2]) * 0.25
    return np.concatenate([S, d1, d2], axis=1).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C, d = card["classes"], card["input"]["bytes"]
    Z = features(X)
    n, F = Z.shape
    assert F == 3 * d - 3
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H_UNITS)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H_UNITS, np.float32)
    W2 = (rng.uniform(-1, 1, (H_UNITS, C)) * math.sqrt(6.0 / H_UNITS)).astype(np.float32)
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
            Sg = h @ W2 + b2
            Sg = Sg - Sg.max(axis=1, keepdims=True)
            P = np.exp(Sg)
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
    out = struct.pack("<4i", MAGIC, d, H_UNITS, C)
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Derivative-feature MLP for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Features (must match train.py): s[j] = (b[j]-127.5)/31.875; z = [s, d1, d2] with
 * d1[j-1] = (s[j]-s[j-1])/2 (j=1..d-1), d2[j-2] = (s[j]-2s[j-1]+s[j-2])/4 (j=2..d-1).
 * Weights: int32 magic 0x44455631, d, H, C; float32 W1[F][H], b1[H], W2[H][C], b2[C], F = 3d-3. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4];
    memcpy(hd, wb, 16);
    if (hd[0] != 0x44455631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d < 3 || H < 1 || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    long F = 3L * d - 3;
    if (nw != 16 + 4L * (F * H + H + (long)H * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W1 = (const float *)(wb + 16), *b1 = W1 + F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * (size_t)F);
    float *hid = malloc(sizeof(float) * (size_t)H);
    float *sc = malloc(sizeof(float) * (size_t)C);
    float *s = malloc(sizeof(float) * (size_t)d);
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *r = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) s[j] = ((float)r[j] - 127.5f) / 31.875f;
        for (int j = 0; j < d; j++) z[j] = s[j];
        for (int j = 1; j < d; j++) z[d + j - 1] = (s[j] - s[j - 1]) * 0.5f;
        for (int j = 2; j < d; j++) z[2 * d - 2 + j - 2] = (s[j] - 2.0f * s[j - 1] + s[j - 2]) * 0.25f;
        for (int u = 0; u < H; u++) {
            float a = b1[u];
            const float *w = W1 + u;
            for (long f = 0; f < F; f++) a += z[f] * w[f * H];
            hid[u] = a > 0.0f ? a : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float a = b2[c];
            for (int u = 0; u < H; u++) a += hid[u] * W2[(long)u * C + c];
            sc[c] = a;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```