```hypothesis
Factorization Machine (FM) with per-feature-value latent vectors (k=8) captures pairwise interactions
that linear models miss. Adult has known feature interactions (education×occupation, marital×sex, etc.).
FM computes interactions in O(d·k) via ||Σv_i||² - Σ||v_i||². Expect >0.8524 dev accuracy at ~1000 Ir/item.
Failure: accuracy ≤ label-linear (0.8524) or Ir/item > 2000.
```
```python
"""Factorization Machine for tabular label tasks: linear + pairwise dot products via latent vectors.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Exports lookup tables for fast C inference.
Format: magic 0x464D5442, d, k, C; float32 w0[C], W_lin[d][256][C], V[d][256][k][C]."""
import json, math, struct, sys

import numpy as np

K = 8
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
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters: w0[C], W_lin[d,256,C], V[d,256,K,C]
    w0 = np.zeros(C, np.float32)
    W_lin = np.zeros((d, 256, C), np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K, C))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = np.zeros_like(w0), np.zeros_like(w0)
    m_W, v_W = np.zeros_like(W_lin), np.zeros_like(W_lin)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # [B, d]
            yb = y[idx]          # [B]
            B = len(yb)

            # Linear scores: w0 + sum_j W_lin[j, xb[:,j], :]
            scores = w0.copy()
            for j in range(d):
                scores += W_lin[j, xb[:, j], :]

            # FM scores: 0.5 * (||sum V_j||^2 - sum ||V_j||^2) per class
            # sum_v[f,c] = sum_j V[j, xb[:,j], f, c]
            sum_v = np.zeros((B, K, C), np.float32)
            sum_v_sq = np.zeros((B, K, C), np.float32)  # sum of squares
            for j in range(d):
                v_j = V[j, xb[:, j], :, :]      # [B, K, C]
                sum_v += v_j
                sum_v_sq += v_j * v_j

            fm = 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=1)  # [B, C]
            scores += fm

            # Softmax cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad = probs / B  # [B, C]

            # Gradients
            gw0 = grad.sum(axis=0)
            gW = np.zeros_like(W_lin)
            gV = np.zeros_like(V)

            for j in range(d):
                xj = xb[:, j]
                # Linear gradient
                for c in range(C):
                    np.add.at(gW[j, :, c], xj, grad[:, c])

                # FM gradient: d/dV_j = (sum_v - v_j) * grad_c
                v_j = V[j, xj, :, :]              # [B, K, C]
                # sum_v_minus_vj = sum_v - v_j  [B, K, C]
                # gV_j[f,c] += sum_b (sum_v[b,f,c] - v_j[b,f,c]) * grad[b,c]
                for c in range(C):
                    for f in range(K):
                        coeff = (sum_v[:, f, c] - v_j[:, f, c]) * grad[:, c]
                        np.add.at(gV[j, :, f, c], xj, coeff)

            t += 1
            # Adam updates
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * (gw0 * gw0)
            m_hat = m_w0 / (1 - beta1 ** t)
            v_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # W_lin
            m_W = beta1 * m_W + (1 - beta1) * gW
            v_W = beta2 * v_W + (1 - beta2) * (gW * gW)
            m_hat = m_W / (1 - beta1 ** t)
            v_hat = v_W / (1 - beta2 ** t)
            W_lin -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # V
            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * (gV * gV)
            m_hat = m_V / (1 - beta1 ** t)
            v_hat = v_V / (1 - beta2 ** t)
            V -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # L2 weight decay (applied after Adam step)
            w0 *= (1 - LR * L2)
            W_lin *= (1 - LR * L2)
            V *= (1 - LR * L2)

    # Write weights
    # magic, d, k, C
    out = struct.pack("<4i", 0x464D5442, d, K, C)
    out += w0.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()

    # Verify size
    expected = 16 + 4 * (C + d * 256 * C + d * 256 * K * C)
    if len(out) != expected:
        print(f"Size mismatch: {len(out)} vs {expected}", file=sys.stderr)
        sys.exit(1)

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index).
 * Format: magic 0x464D5442, d, K, C; float32 w0[C], W_lin[d][256][C], V[d][256][K][C]. */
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
    if (nw < 16 || hd[0] != 0x464D5442) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || d > 256 || K < 1 || K > 64) {
        fprintf(stderr, "bad dims\n"); return 3;
    }
    long expected = 16L + 4L * (C + (long)d * 256 * C + (long)d * 256 * K * C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *w0 = p; p += C;
    const float *W_lin = p; p += (long)d * 256 * C;
    const float *V = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score[256];  // C <= 256
        for (int c = 0; c < C; c++) score[c] = w0[c];

        // Linear term + accumulate V for FM
        float sum_v[64][256];  // [K][C], K<=64, C<=256
        float sum_v_sq[64][256];
        for (int f = 0; f < K; f++)
            for (int c = 0; c < C; c++)
                sum_v[f][c] = sum_v_sq[f][c] = 0.0f;

        for (int j = 0; j < d; j++) {
            int v = xi[j];
            const float *Wj = W_lin + ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) score[c] += Wj[c];

            const float *Vj = V + (((long)j * 256 + v) * K * C);
            for (int f = 0; f < K; f++) {
                const float *Vjf = Vj + (long)f * C;
                for (int c = 0; c < C; c++) {
                    float val = Vjf[c];
                    sum_v[f][c] += val;
                    sum_v_sq[f][c] += val * val;
                }
            }
        }

        // FM term: 0.5 * sum_f,c (sum_v^2 - sum_v_sq)
        for (int c = 0; c < C; c++) {
            float fm = 0.0f;
            for (int f = 0; f < K; f++) {
                float sv = sum_v[f][c];
                fm += sv * sv - sum_v_sq[f][c];
            }
            score[c] += 0.5f * fm;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```