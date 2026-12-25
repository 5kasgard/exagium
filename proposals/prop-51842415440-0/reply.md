```hypothesis
Family: label-fm — a second-order factorization machine over the card's byte features. Each byte position
j and value x gets a learned linear weight W[c,j,x] and an M-dimensional embedding V[c,j,x,:]; the score is
the linear term plus 0.5*((sum_j v_j)^2 - sum_j v_j^2), i.e. all pairwise feature interactions in closed form.
Why here: Adult's label depends heavily on interactions (education x occupation, hours x age) that the
byte-table linear model (0.8524) cannot express; FM adds exactly those interactions while keeping inference
at O(d*M) adds/mults per item (d=14, M=8), far below label-gbdt's tree walks. Expected: accuracy between
label-linear and label-gbdt, likely ~0.86+, at a fraction of gbdt's 7570 Ir/item — matching mlp16 accuracy
(~0.859) at lower cost would already be a win; beating 0.8664 would be the strong result.
Falsification: if dev accuracy lands at or below label-linear (<=0.852), the binned interactions add nothing
over the linear term and the family is not useful for this task.
Determinism: fixed seed, single-threaded numpy, SGD with per-step float64 state; weights are pure float32
tables so double training is byte-identical.
```

```python
"""label-fm: second-order factorization machine for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Each (class, byte position, byte value) gets a linear weight and an M-dim embedding; score = linear term +
0.5*((sum_j v_j)^2 - sum_j v_j^2) (all pairwise interactions, closed form). Softmax cross-entropy, SGD with
decaying lr, small L2. Byte value 255 (unseen) has its own row, trained toward zero by L2.
Weights: int32 magic 0x464D5431, d, C, M; float32 w0[C]; float32 W[C*d*256] at ((c*d+j)*256+x);
float32 V[C*d*256*M] at (((c*d+j)*256+x)*M+m)."""
import json, math, struct, sys

import numpy as np

M = 8
SEED = 1
LR0, LR_DECAY = 0.05, 2e-5
L2W, L2V = 1e-6, 3e-6
BATCH = 256
SAMPLES = 900000
MAX_EPOCHS = 60
MAGIC = 0x464D5431  # "FMT1"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    rng = np.random.default_rng(SEED)
    w0 = np.zeros(C, np.float64)
    W = np.zeros((C, d, 256), np.float64)
    V = rng.standard_normal((C, d, 256, M)) * 0.01
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(idx)
            lin = np.broadcast_to(w0[:, None], (C, B)).copy()
            S = np.zeros((C, B, M))
            Qs = np.zeros((C, B, M))
            for j in range(d):
                xj = xb[:, j]
                lin += W[:, j, xj]
                Vr = V[:, j, xj]
                S += Vr
                Qs += Vr * Vr
            sc = lin + 0.5 * ((S * S).sum(0) - Qs.sum(0))
            sc -= sc.max(axis=0, keepdims=True)
            P = np.exp(sc)
            P /= P.sum(axis=0, keepdims=True)
            G = P.copy()
            G[yb, np.arange(B)] -= 1.0
            G /= B
            dw0 = G.sum(axis=1)
            dW = np.zeros_like(W)
            Vg = np.zeros_like(V)
            for j in range(d):
                xj = xb[:, j]
                np.add.at(dW[:, j], xj, G)
                dVr = G[:, :, None] * (S - V[:, j, xj])
                np.add.at(Vg[:, j], xj, dVr)
            lr = LR0 / (1.0 + LR_DECAY * t)
            t += 1
            w0 -= lr * dw0
            W -= lr * (dW + L2W * W)
            V -= lr * (Vg + L2V * V)
    out = struct.pack("<4i", MAGIC, d, C, M)
    out += w0.astype("<f4").tobytes()
    out += np.ascontiguousarray(W).astype("<f4").tobytes()
    out += np.ascontiguousarray(V).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fm: second-order factorization machine over byte features. ./infer weights.bin in.rec N
 * Input records are d bytes; output is one byte, the argmax class (first max wins).
 * Weights: int32 magic 0x464D5431, d, C, M; float32 w0[C]; float32 W[C*d*256] at ((c*d+j)*256+x);
 * float32 V[C*d*256*M] at (((c*d+j)*256+x)*M+m). Score_c = w0[c] + sum_j W[.] + 0.5*(|sum v|^2 - |v|^2). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FM_MAGIC 0x464D5431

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
    if (nw < 16 || hd[0] != FM_MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], M = hd[3];
    if (d < 1 || d > 4096 || C < 1 || C > 256 || M < 1 || M > 1024 ||
        nw != 16 + 4L * (C + (long)C * d * 256 + (long)C * d * 256 * M)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *w0 = (const float *)(hd + 4);
    const float *W = w0 + C;
    const float *V = W + (long)C * d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    float *S = malloc(sizeof(float) * M);
    float *Q = malloc(sizeof(float) * M);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int m = 0; m < M; m++) { S[m] = 0.0f; Q[m] = 0.0f; }
        for (int c = 0; c < C; c++) acc[c] = w0[c];
        for (int j = 0; j < d; j++) {
            int xv = xi[j];
            const float *Wj = W + ((long)j << 8) + xv * (size_t)0; /* base of W[c*d*256 + j*256 + x] below */
            for (int c = 0; c < C; c++)
                acc[c] += W[(size_t)c * d * 256 + (size_t)j * 256 + xv];
            const float *Vj = V + ((size_t)j * 256 + xv) * (size_t)C * M;
            for (int c = 0; c < C; c++) {
                const float *v = Vj + (size_t)c * M;
                for (int m = 0; m < M; m++) { S[m] += v[m]; Q[m] += v[m] * v[m]; }
            }
        }
        unsigned char best = 0;
        float bestsc = -1e30f;
        for (int c = 0; c < C; c++) {
            float quad = 0.0f;
            for (int m = 0; m < M; m++) quad += S[m] * S[m] - Q[m];
            float sc = acc[c] + 0.5f * quad;
            if (sc > bestsc) { bestsc = sc; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    free(acc); free(S); free(Q); free(x); free(hd);
    return 0;
}
```