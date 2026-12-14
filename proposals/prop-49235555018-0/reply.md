```hypothesis
Family: label-rff (Random Fourier Features + Linear). Optdigits has non-linear stroke boundaries; RFF approximates an RBF kernel which captures local similarity well. Frozen random features prevent overfitting on 2867 samples while the linear top layer trains fast. If dev accuracy ≤ 0.9613 (label-linear) or instr/item > label-mlp16, the hypothesis fails.
```
```python
"""label-rff: Random Fourier Features (RBF kernel approx) + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: int32 magic 0x52464631, d, D, C; float32 Wr[D*d], br[D], Wl[D*C], bl[C].
Inference: h = cos(x @ Wr.T + br) * sqrt(2/D); scores = h @ Wl + bl; argmax."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
# Tuned on last 20% of train (validation split): D=128, gamma=0.5
D = 128
GAMMA = 0.5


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
    rng = np.random.default_rng(SEED)

    # Per-feature standardization (all ordinal per card)
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0

    # Random Fourier weights for RBF kernel: W ~ N(0, gamma*I), b ~ U(0, 2pi)
    Wr = rng.normal(0, math.sqrt(GAMMA), (D, d)).astype(np.float32)
    br = rng.uniform(0, 2 * math.pi, D).astype(np.float32)

    # Absorb standardization: x_std = (x - mu)/sd => Wr @ x_std + br = (Wr/sd) @ x + (br - Wr @ mu/sd)
    Wr_adj = (Wr / sd).astype(np.float32)
    br_adj = (br - (Wr @ (mu / sd))).astype(np.float32)

    # Compute features on training set
    Xf = X.astype(np.float32)
    Z = np.cos(Xf @ Wr_adj.T + br_adj) * math.sqrt(2.0 / D)  # (n, D)
    n, Dfeat = Z.shape
    assert Dfeat == D

    # Linear classifier on features (same Adam as label-linear)
    Wl = np.zeros((D, C), np.float32)
    bl = np.zeros(C, np.float32)
    params = [Wl, bl]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits, dtype=np.float32)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ Wl + bl
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * Wl, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, d, D, C; then Wr_adj[D*d], br_adj[D], Wl[D*C], bl[C]
    out = struct.pack("<4i", 0x52464631, d, D, C)
    out += Wr_adj.astype("<f4").tobytes()
    out += br_adj.astype("<f4").tobytes()
    out += Wl.astype("<f4").tobytes()
    out += bl.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rff inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: 1 byte class.
 * Weights format: int32 magic=0x52464631, d, D, C; float32 Wr[D*d], br[D], Wl[D*C], bl[C].
 * Computes h = cos(x @ Wr^T + br) * sqrt(2/D); scores = h @ Wl + bl; argmax. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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
    if (nw < 16 || hd[0] != 0x52464631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)D * d + D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *Wr = (const float *)(hd + 4);
    const float *br = Wr + (long)D * d;
    const float *Wl = br + D;
    const float *bl = Wl + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * D);
    float *sc = malloc(sizeof(float) * C);
    const float scale = sqrtf(2.0f / D);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // h = cos(x @ Wr^T + br) * scale
        for (int u = 0; u < D; u++) {
            float sum = br[u];
            const float *wru = Wr + (long)u * d;
            for (int j = 0; j < d; j++) sum += xi[j] * wru[j];
            h[u] = cosf(sum) * scale;
        }

        // scores = h @ Wl + bl
        for (int c = 0; c < C; c++) sc[c] = bl[c];
        for (int u = 0; u < D; u++) {
            float hu = h[u];
            const float *wlu = Wl + (long)u * C;
            for (int c = 0; c < C; c++) sc[c] += hu * wlu[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```