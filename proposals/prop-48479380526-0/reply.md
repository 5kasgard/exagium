```hypothesis
Factorization Machine (FM) with shared low-rank embeddings captures all pairwise pixel interactions in O(d*R) inference time. The 8x8 optdigits grid has strong local correlations (strokes, loops) that linear models miss; FM models O(d^2) interactions via rank-R factorization. With R=4 it should beat label-linear (0.961) and approach label-mlp16 (0.977) at ~2x linear cost. Failure: dev accuracy < 0.965 (underfit) or dev << train (overfit).
```
```python
"""Factorization Machine for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Exports: magic 0x464D4C31, d, R, C; float32 W1[d][256][C], b[C], U[d][256][R], V[R][C].
Inference: score_c = b_c + sum_j W1[j][x_j][c] + 0.5 * sum_r V[r][c] * (S_r^2 - Q_r)
where S_r = sum_j U[j][x_j][r], Q_r = sum_j U[j][x_j][r]^2."""
import json, math, struct, sys

import numpy as np

R = 4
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
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # Parameters: W1[d,256,C], b[C], U[d,256,R], V[R,C]
    W1 = (rng.uniform(-1, 1, (d, 256, C)) * math.sqrt(6.0 / (256 * C))).astype(np.float32)
    b = np.zeros(C, np.float32)
    U = (rng.uniform(-1, 1, (d, 256, R)) * math.sqrt(6.0 / (256 * R))).astype(np.float32)
    V = (rng.uniform(-1, 1, (R, C)) * math.sqrt(6.0 / R)).astype(np.float32)
    params = [W1, b, U, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi, yy = X[idx], y[idx]
            m = len(yy)

            # Forward
            # Linear term: sum_j W1[j, xi_j, :] -> (m, C)
            lin = b + np.sum(W1[np.arange(d)[:, None], xi.T, :], axis=0).T  # (m, C)

            # Interaction term: for each r, S_r = sum_j U[j, xi_j, r], Q_r = sum_j U[j, xi_j, r]^2
            # U_gathered: (m, d, R)
            U_g = U[np.arange(d)[:, None], xi.T, :].transpose(1, 0, 2)  # (m, d, R)
            S = U_g.sum(axis=1)  # (m, R)
            Q = (U_g * U_g).sum(axis=1)  # (m, R)
            # 0.5 * V[r, c] * (S_r^2 - Q_r) summed over r
            inter = 0.5 * ((S * S - Q) @ V)  # (m, C)

            logits = lin + inter  # (m, C)

            # Softmax + gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(m), yy] -= 1.0
            grad_logits = (probs / m).astype(np.float32)  # (m, C)

            # Gradients
            # dL/dW1[j, v, c] = sum_{i: xi_j=v} grad_logits[i, c] + L2 * W1[j, v, c]
            # dL/db[c] = sum_i grad_logits[i, c]
            # dL/dV[r, c] = 0.5 * sum_i (S_ir^2 - Q_ir) * grad_logits[i, c] + L2 * V[r, c]
            # dL/dU[j, v, r] = sum_{i: xi_j=v} [ sum_c grad_logits[i, c] * V[r, c] * (S_ir - U[j, v, r]) ] + L2 * U[j, v, r]

            gW1 = np.zeros_like(W1)
            gb = grad_logits.sum(axis=0)
            gV = np.zeros_like(V)
            gU = np.zeros_like(U)

            # Accumulate gW1 and gU via scatter-add
            for j in range(d):
                vals = xi[:, j]
                for v in np.unique(vals):
                    mask = (vals == v)
                    if not mask.any():
                        continue
                    g = grad_logits[mask].sum(axis=0)  # (C,)
                    gW1[j, v] += g
                    # For U: need S_ir for these samples
                    S_masked = S[mask]  # (k, R)
                    U_jv = U[j, v]  # (R,)
                    # dL/dU = sum_c V[r,c] * grad_logits[i,c] * (S_ir - U_jv_r)
                    # = (grad_logits[mask] @ V.T) * (S_masked - U_jv)  summed over i
                    coeff = grad_logits[mask] @ V.T  # (k, R)
                    gU[j, v] += (coeff * (S_masked - U_jv)).sum(axis=0)

            # gV
            for r in range(R):
                gV[r] = 0.5 * ((S[:, r] * S[:, r] - Q[:, r])[:, None] * grad_logits).sum(axis=0)

            # L2 regularization
            gW1 += L2 * W1
            gV += L2 * V
            gU += L2 * U

            grads = [gW1, gb, gU, gV]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                p -= LR * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, d, R, C; W1, b, U, V (all float32 little-endian)
    out = struct.pack("<4i", 0x464D4C31, d, R, C)
    out += W1.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += U.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine for label tasks: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], R = hd[2], C = hd[3];
    if (C < 1 || C > 256 || R < 1 || R > 64) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + C + (long)d * 256 * R + (long)R * C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *W1 = p; p += (long)d * 256 * C;
    const float *b  = p; p += C;
    const float *U  = p; p += (long)d * 256 * R;
    const float *V  = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *score = malloc(sizeof(float) * C);
    float *S = malloc(sizeof(float) * R);
    float *Q = malloc(sizeof(float) * R);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Linear term */
        memcpy(score, b, sizeof(float) * C);
        for (int j = 0; j < d; j++) {
            const float *w = W1 + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) score[c] += w[c];
        }

        /* Interaction term: S_r = sum_j U[j,xi_j,r], Q_r = sum_j U^2 */
        memset(S, 0, sizeof(float) * R);
        memset(Q, 0, sizeof(float) * R);
        for (int j = 0; j < d; j++) {
            const float *u = U + ((long)j * 256 + xi[j]) * R;
            for (int r = 0; r < R; r++) {
                float val = u[r];
                S[r] += val;
                Q[r] += val * val;
            }
        }
        for (int r = 0; r < R; r++) {
            float coeff = 0.5f * (S[r] * S[r] - Q[r]);
            for (int c = 0; c < C; c++) score[c] += coeff * V[(long)r * C + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```