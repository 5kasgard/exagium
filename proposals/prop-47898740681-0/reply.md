```hypothesis
Family: label-adjpair (linear / 1-hidden-layer MLP on original pixels + products of 4-connected neighbors).
Why: Optdigits pixels have strong local spatial structure (strokes); adjacent-pair products capture edge/corner patterns
that a purely linear model misses, while the table-lookup inference stays extremely fast (same memory-access pattern
as label-linear, just 112 extra 257-entry tables). With H=16 it should reach ~0.975–0.980 dev accuracy.
Failure signal: If dev accuracy ≤ 0.9613 (label-linear), the pairwise terms add no useful signal for this task.
```
```python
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


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d_orig = card["input"]["bytes"]  # 64
    assert d_orig == 64

    # 4-connected neighbor pairs: horizontal (56) + vertical (56) = 112
    pair_idx = []
    for r in range(8):
        for c in range(7):
            pair_idx.append((r * 8 + c, r * 8 + c + 1))
    for r in range(7):
        for c in range(8):
            pair_idx.append((r * 8 + c, (r + 1) * 8 + c))
    n_pairs = len(pair_idx)  # 112

    # Per-feature encodings (z-scored)
    enc_orig = []
    for j in range(d_orig):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        enc_orig.append(((np.arange(256) - mu) / sd)[:, None])

    X_pair = X[:, [i for i, _ in pair_idx]] * X[:, [j for _, j in pair_idx]]
    enc_pair = []
    for k in range(n_pairs):
        v = X_pair[:, k].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        enc_pair.append(((np.arange(257) - mu) / sd)[:, None])  # product 0..256

    # Build design matrix Z (n x (d_orig + n_pairs))
    Z_list = []
    for j in range(d_orig):
        Z_list.append(enc_orig[j][X[:, j]])
    for k in range(n_pairs):
        prod = X[:, pair_idx[k][0]] * X[:, pair_idx[k][1]]
        Z_list.append(enc_pair[k][prod])
    Z = np.concatenate(Z_list, axis=1).astype(np.float32)

    n, k = Z.shape  # k = 176
    W = H if H else C
    rng = np.random.default_rng(SEED)

    if H:
        W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((k, C), np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]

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

            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = sg(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = sg(z @ W1 + b1)
                grads = [z.T @ g + L2 * W1, g.sum(0)]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export lookup tables: T_orig[d_orig][256][W], T_pair[n_pairs][257][W]
    T_orig = np.zeros((d_orig, 256, W), dtype=np.float32)
    for j in range(d_orig):
        T_orig[j] = (enc_orig[j].astype(np.float32) @ W1[j:j + 1, :]).astype(np.float32)

    T_pair = np.zeros((n_pairs, 257, W), dtype=np.float32)
    for k in range(n_pairs):
        T_pair[k] = (enc_pair[k].astype(np.float32) @ W1[d_orig + k:d_orig + k + 1, :]).astype(np.float32)

    magic = 0x50414952  # "PAIR"
    hdr = struct.pack("<5i", magic, d_orig, n_pairs, H, C)
    out = hdr + T_orig.tobytes() + T_pair.tobytes() + b1.astype("<f4").tobytes()
    if H:
        out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 20 || hd[0] != 0x50414952) { fprintf(stderr, "bad weights\n"); return 3; }
    int d_orig = hd[1], n_pairs = hd[2], H = hd[3], C = hd[4], W = H ? H : C;
    if (C < 1 || C > 256 || d_orig != 64 || n_pairs != 112) {
        fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d_orig * 256 * W + (long)n_pairs * 257 * W + W + (H ? (long)H * C + C : 0));
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T_orig = (const float *)(hd + 5);
    const float *T_pair = T_orig + (long)d_orig * 256 * W;
    const float *b1 = T_pair + (long)n_pairs * 257 * W;
    const float *W2 = b1 + W;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W);
    float *s = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d_orig) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d_orig); return 3; }

        for (int w = 0; w < W; w++) acc[w] = b1[w];

        for (int j = 0; j < d_orig; j++) {
            const float *t = T_orig + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }

        int pidx = 0;
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 7; c++) {
                int prod = xi[r * 8 + c] * xi[r * 8 + c + 1];
                const float *t = T_pair + ((long)pidx * 257 + prod) * W;
                for (int w = 0; w < W; w++) acc[w] += t[w];
                pidx++;
            }
        for (int r = 0; r < 7; r++)
            for (int c = 0; c < 8; c++) {
                int prod = xi[r * 8 + c] * xi[(r + 1) * 8 + c];
                const float *t = T_pair + ((long)pidx * 257 + prod) * W;
                for (int w = 0; w < W; w++) acc[w] += t[w];
                pidx++;
            }

        const float *sc = acc;
        if (H) {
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