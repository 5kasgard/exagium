```hypothesis
Tensor-Train Language Model (label-tt): factorizes the 17-way joint distribution of 16 context chars + next char into a matrix product chain (MPS) with bond dimension R=16. Captures long-range dependencies beyond fixed-order Markov models like Kneser-Ney, with O(L·R² + C·R) inference cost (~5k ops). Beats Kneser-Ney (0.5157) by modeling variable-length interactions; if dev accuracy < 0.45, rank is insufficient or optimization fails.
```
```python
import json, math, struct, sys
import numpy as np

R = 16
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 50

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
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    G = []
    G.append(rng.normal(0, 0.01, (C, R)).astype(np.float32))
    for _ in range(d - 1):
        G.append(rng.normal(0, 0.01, (R, C, R)).astype(np.float32))
    G.append(rng.normal(0, 0.01, (R, C)).astype(np.float32))

    m = [np.zeros_like(g) for g in G]
    v_adam = [np.zeros_like(g) for g in G]
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(idx)

            prefixes = []
            v = G[0][xb[:, 0]]
            prefixes.append(v.copy())
            for i in range(1, d):
                mats = G[i][:, xb[:, i], :].transpose(1, 0, 2)
                v = (v[:, None, :] @ mats).squeeze(1)
                v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)
                prefixes.append(v.copy())

            scores = v @ G[d]
            scores_max = scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores - scores_max)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            dscores = probs
            dscores[np.arange(B), yb] -= 1.0
            dscores /= B

            dGd = prefixes[-1].T @ dscores
            dv = dscores @ G[d].T

            dG = [None] * (d + 1)
            dG[d] = dGd
            for i in range(d - 1, -1, -1):
                if i == 0:
                    dG0 = np.zeros((C, R), dtype=np.float32)
                    np.add.at(dG0, xb[:, 0], dv)
                    dG[0] = dG0
                else:
                    dGi = np.zeros((R, C, R), dtype=np.float32)
                    v_prev = prefixes[i - 1]
                    outer = v_prev[:, :, None] * dv[:, None, :]
                    for b in range(B):
                        c = xb[b, i]
                        dGi[:, c, :] += outer[b]
                    dG[i] = dGi
                mats = G[i][:, xb[:, i], :].transpose(1, 0, 2)
                dv = (dv[:, None, :] @ mats.transpose(0, 2, 1)).squeeze(1)

            for i in range(d + 1):
                dG[i] += L2 * G[i]

            t += 1
            for i in range(d + 1):
                m[i] = 0.9 * m[i] + 0.1 * dG[i]
                v_adam[i] = 0.999 * v_adam[i] + 0.001 * dG[i] * dG[i]
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v_adam[i] / (1 - 0.999 ** t)
                G[i] -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x54544C4D
    out = struct.pack("<4i", magic, d, R, C)
    for i in range(d + 1):
        out += G[i].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 16 || hd[0] != 0x54544C4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], R = hd[2], C = hd[3];
    if (d != 16 || C != 65 || R <= 0) { fprintf(stderr, "bad params\n"); return 3; }
    long expected = 16 + 4L * (2L * C * R + (long)(d - 1) * R * R * C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *G0 = ptr; ptr += C * R;
    const float *Gmid[15];
    for (int i = 0; i < d - 1; i++) {
        Gmid[i] = ptr;
        ptr += (long)R * C * R;
    }
    const float *Gd = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *v = malloc(sizeof(float) * R);
    float *vnew = malloc(sizeof(float) * R);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        const float *g0 = G0 + xi[0] * R;
        for (int r = 0; r < R; r++) v[r] = g0[r];

        float norm = 0;
        for (int r = 0; r < R; r++) norm += v[r] * v[r];
        norm = sqrtf(norm) + 1e-8f;
        for (int r = 0; r < R; r++) v[r] /= norm;

        for (int step = 1; step < d; step++) {
            const float *G = Gmid[step - 1] + (long)xi[step] * R * R;
            for (int r = 0; r < R; r++) vnew[r] = 0.0f;
            for (int r1 = 0; r1 < R; r1++) {
                float val = v[r1];
                if (val == 0.0f) continue;
                const float *Grow = G + r1 * R;
                for (int r2 = 0; r2 < R; r2++) vnew[r2] += val * Grow[r2];
            }
            norm = 0;
            for (int r = 0; r < R; r++) norm += vnew[r] * vnew[r];
            norm = sqrtf(norm) + 1e-8f;
            for (int r = 0; r < R; r++) v[r] = vnew[r] / norm;
        }

        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            for (int r = 0; r < R; r++) sum += v[r] * Gd[r * C + c];
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(v); free(vnew); free(scores);
    return 0;
}
```