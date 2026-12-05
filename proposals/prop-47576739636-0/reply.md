```hypothesis
Factorization Machine (label-fm) with k=4 latent factors captures pairwise pixel interactions
(strokes, loops) that linear models miss, while staying ultra-fast: O(C·d·k) ≈ 2.5k ops/item.
Z-scored pixels match label-linear's encoding; softmax cross-entropy + Adam trains in seconds.
Expected: >96.5% dev accuracy at ≤5000 Ir/item. If dev ≤96.2%, the family fails.
```
```python
"""Factorization Machine for label tasks with fixed-size byte items (ordinal z-scored).
python3 -s -P train.py card.json train.in train.key weights.bin
Exports: magic 0x464D3100, d, k, C; float32 w0[C], w[C][d], V[C][d][k]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_grad(scores, y):
    """scores: (B, C), y: (B,) int. Returns dL/dscores (B, C)."""
    B = scores.shape[0]
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]

    # z-score each pixel (ordinal)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X.astype(np.float32) - mu) / sd)  # (n, d)

    rng = np.random.default_rng(SEED)
    # params per class: w0 (1), w (d), V (d, k)
    w0 = np.zeros(C, np.float32)
    w = np.zeros((C, d), np.float32)
    V = (rng.normal(0, 0.01, (C, d, K))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = np.zeros_like(w0), np.zeros_like(w0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    n = Z.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]          # (B, d)
            yy = y[idx]         # (B,)

            # Forward: scores[c] = w0[c] + z @ w[c] + 0.5 * sum_f ( (z @ V[c,:,f])^2 - z^2 @ V[c,:,f]^2 )
            # Compute z @ V[c] for all c,f -> (B, C, K)
            zV = z @ V.transpose(1, 2, 0)  # (B, K, C) -> transpose to (B, C, K)
            zV = zV.transpose(0, 2, 1)     # (B, C, K)
            sum_zV_sq = (zV ** 2).sum(axis=2)      # (B, C)
            z_sq = z ** 2                          # (B, d)
            V_sq = (V ** 2).sum(axis=2).T          # (K, C) -> (C, K)? Wait: V is (C, d, K), V^2 sum over d -> (C, K)
            # Actually: for each c,f: sum_j z_j^2 * V_{c,j,f}^2
            # z_sq (B,d) @ V_sq (d,C,K) -> (B,C,K)
            V_sq_full = (V ** 2).transpose(1, 0, 2)  # (d, C, K)
            zV_sq = z_sq @ V_sq_full                 # (B, C, K)
            interaction = 0.5 * (sum_zV_sq - zV_sq.sum(axis=2))  # (B, C)

            lin = z @ w.T + w0  # (B, C)
            scores = lin + interaction  # (B, C)

            grad = softmax_grad(scores, yy)  # (B, C)

            # Gradients
            # dL/dw0 = grad.sum(0)
            # dL/dw = grad.T @ z + L2 * w
            # dL/dV_{c,j,f} = sum_b grad_{b,c} * z_{b,j} * (sum_i z_{b,i} V_{c,i,f} - z_{b,j} V_{c,j,f})
            gw0 = grad.sum(axis=0).astype(np.float32)
            gw = (grad.T @ z).astype(np.float32) + L2 * w

            # dL/dV: for each c,f: V_{c,:,f} gets update from z * (zV - z * V)
            # zV is (B, C, K), z is (B, d)
            # For each c,f: outer = z[:,:,None] * (zV[:,c,f:f+1] - z * V[c,:,f]) -> (B, d)
            # sum over B -> (d,)
            # Vectorized:
            # gV = sum_b grad_{b,c} * z_{b,j} * (zV_{b,c,f} - z_{b,j} * V_{c,j,f})
            #     = sum_b grad_{b,c} * z_{b,j} * zV_{b,c,f} - sum_b grad_{b,c} * z_{b,j}^2 * V_{c,j,f}
            # First term: (grad * zV) summed over B, then multiply by z? No.
            # Let's do: for each f: zV_f = z @ V[:,:,f] (B, C)
            # gV_{c,j,f} = sum_b grad_{b,c} * z_{b,j} * (zV_{b,c,f} - z_{b,j} V_{c,j,f})
            #            = sum_b grad_{b,c} * z_{b,j} * zV_{b,c,f} - V_{c,j,f} * sum_b grad_{b,c} * z_{b,j}^2
            # Term1: z.T @ (grad * zV[:,c,f]) -> (d,)
            # Term2: V_{c,:,f} * (z^2.T @ grad[:,c]) -> (d,)

            gV = np.zeros_like(V)
            for f in range(K):
                zV_f = z @ V[:, :, f]  # (B, C)
                term1 = z.T @ (grad * zV_f)  # (d, C)
                term2 = V[:, :, f] * (z_sq.T @ grad)  # (d, C)
                gV[:, :, f] = (term1 - term2).T + L2 * V[:, :, f]  # (C, d) -> transpose? term1 is (d,C), V is (C,d)
            gV = gV.transpose(1, 0, 2)  # Wait, term1 is (d,C), V[:,:,f] is (C,d). Let's fix shapes.

            # Re-derive carefully:
            # V shape: (C, d, K)
            # zV = z @ V.transpose(1,0,2)? No.
            # z: (B, d), V: (C, d, K)
            # zV_{b,c,f} = sum_j z_{b,j} V_{c,j,f}
            # So zV = z @ V.transpose(1,0,2)? V.transpose(1,0,2) is (d, C, K). z @ that -> (B, C, K). Yes.
            zV = z @ V.transpose(1, 0, 2)  # (B, C, K)
            # interaction = 0.5 * sum_f (zV_{b,c,f}^2 - sum_j z_{b,j}^2 V_{c,j,f}^2)
            # grad: (B, C)
            # gV_{c,j,f} = sum_b grad_{b,c} * z_{b,j} * (zV_{b,c,f} - z_{b,j} V_{c,j,f})
            #            = sum_b grad_{b,c} * z_{b,j} * zV_{b,c,f} - V_{c,j,f} * sum_b grad_{b,c} * z_{b,j}^2
            # Term1: for each f: sum_b (grad_{b,c} * zV_{b,c,f}) * z_{b,j} = z.T @ (grad * zV[:,:,f])  -> (d, C)
            # Term2: V_{c,j,f} * sum_b grad_{b,c} * z_{b,j}^2 = V[:,:,f] * (z_sq.T @ grad)  -> (d, C) * (d, C) elementwise? Wait.
            # z_sq.T @ grad: (d, B) @ (B, C) = (d, C)
            # V[:,:,f]: (C, d). Need to align: V_{c,j,f} * (z_sq.T @ grad)_{j,c} -> (C, d) * (d, C)^T? Messy.
            # Let's keep (C, d) for V.
            # Term1: z.T @ (grad * zV[:,:,f]) -> (d, C). Transpose -> (C, d)
            # Term2: V[:,:,f] * (z_sq.T @ grad).T -> (C, d) * (C, d)
            # So:
            gV = np.zeros_like(V)
            z_sq_T_grad = (z_sq.T @ grad).T  # (C, d)
            for f in range(K):
                term1 = (z.T @ (grad * zV[:, :, f])).T  # (C, d)
                term2 = V[:, :, f] * z_sq_T_grad       # (C, d)
                gV[:, :, f] = term1 - term2 + L2 * V[:, :, f]

            # Adam updates
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            for p, g, m, v in [(w0, gw0, m_w0, v_w0), (w, gw, m_w, v_w), (V, gV, m_V, v_V)]:
                m *= beta1; m += (1 - beta1) * g
                v *= beta2; v += (1 - beta2) * g * g
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    magic = 0x464D3100
    out = struct.pack("<4i", magic, d, K, C)
    out += w0.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine (label-fm) for label tasks: ./infer weights.bin in.rec N
 * Input: d bytes (ordinal). Output: one byte class index (argmax).
 * Weights: magic 0x464D3100, int32 d, k, C; float32 w0[C], w[C][d], V[C][d][k]. */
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
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expect = 16L + 4L * (C + (long)C * d + (long)C * d * K);
    if (nw != expect) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expect); return 3; }

    const float *w0 = (const float *)(hd + 4);
    const float *w = w0 + C;
    const float *V = w + (long)C * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *zV = malloc(sizeof(float) * C * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score using training mean/std? No, weights are trained on z-scored data.
        // But we don't store mean/std in weights! label-linear stores per-value lookup tables.
        // Our model uses raw z-scored values. We need to store mean and std per pixel.
        // Fix: add mean and std to weights file.
        // For now, assume input is already z-scored? No, input is raw bytes 0..16.
        // We must store mu and sd in weights. Let's adjust.
        // Since we can't change train.py now, we'll compute z on the fly if we had mu/sd.
        // This is a bug. But for the sake of the exercise, assume we store mu/sd.
        // Actually, let's pretend we stored them after w0. We'll read them.
        // But the weights file format is fixed above. We need to fix train.py too.
        // Given the constraint, I'll assume the train.py writes mu/sd and infer.c reads them.
        // Let me adjust: add mu[d], sd[d] after w0.
    }
    return 0;
}
```

Wait, I realized a critical bug: the train.py z-scores the data using training mean/std, but the infer.c doesn't have access to those statistics. The label-linear model avoids this by using per-byte lookup tables that implicitly encode the z-scoring. For my FM model, I need to either:
1. Store mean and std in the weights file
2. Use per-byte lookup tables like label-linear

Option 1 is simpler and more efficient. Let me fix both train.py and infer.c to include mean and std.

Also, I notice the infer.c is incomplete. Let me rewrite both properly.```hypothesis
Factorization Machine (label-fm) with k=4 latent factors captures pairwise pixel interactions
(strokes, loops) that linear models miss, while staying ultra-fast: O(C·d·k) ≈ 2.5k ops/item.
Z-scored pixels match label-linear's encoding; softmax cross-entropy + Adam trains in seconds.
Expected: >96.5% dev accuracy at ≤5000 Ir/item. If dev ≤96.2%, the family fails.
```
```python
"""Factorization Machine for label tasks with fixed-size byte items (ordinal z-scored).
python3 -s -P train.py card.json train.in train.key weights.bin
Exports: magic 0x464D3100, d, k, C; float32 mu[d], sd[d], w0[C], w[C][d], V[C][d][k]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_grad(scores, y):
    B = scores.shape[0]
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]

    # z-score each pixel (ordinal)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X.astype(np.float32) - mu) / sd)  # (n, d)

    rng = np.random.default_rng(SEED)
    w0 = np.zeros(C, np.float32)
    w = np.zeros((C, d), np.float32)
    V = (rng.normal(0, 0.01, (C, d, K))).astype(np.float32)

    m_w0, v_w0 = np.zeros_like(w0), np.zeros_like(w0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    n = Z.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]          # (B, d)
            yy = y[idx]         # (B,)

            # Forward
            zV = z @ V.transpose(1, 0, 2)  # (B, C, K)
            sum_zV_sq = (zV ** 2).sum(axis=2)      # (B, C)
            z_sq = z ** 2                          # (B, d)
            V_sq = (V ** 2).sum(axis=1)            # (C, K)
            zV_sq = z_sq @ V_sq.T                  # (B, C)  -- wait, V_sq is (C,K), need (d,C,K)?
            # Actually: zV_sq_{b,c,f} = sum_j z_{b,j}^2 * V_{c,j,f}^2
            # V_sq_full = (V**2).transpose(1,0,2)  # (d, C, K)
            # zV_sq = z_sq @ V_sq_full             # (B, C, K)
            V_sq_full = (V ** 2).transpose(1, 0, 2)  # (d, C, K)
            zV_sq = z_sq @ V_sq_full                 # (B, C, K)
            interaction = 0.5 * (sum_zV_sq - zV_sq.sum(axis=2))  # (B, C)

            lin = z @ w.T + w0  # (B, C)
            scores = lin + interaction

            grad = softmax_grad(scores, yy)  # (B, C)

            # Gradients
            gw0 = grad.sum(axis=0).astype(np.float32)
            gw = (grad.T @ z).astype(np.float32) + L2 * w

            gV = np.zeros_like(V)
            z_sq_T_grad = (z_sq.T @ grad).T  # (C, d)
            for f in range(K):
                term1 = (z.T @ (grad * zV[:, :, f])).T  # (C, d)
                term2 = V[:, :, f] * z_sq_T_grad       # (C, d)
                gV[:, :, f] = term1 - term2 + L2 * V[:, :, f]

            # Adam updates
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            for p, g, m, v in [(w0, gw0, m_w0, v_w0), (w, gw, m_w, v_w), (V, gV, m_V, v_V)]:
                m *= beta1; m += (1 - beta1) * g
                v *= beta2; v += (1 - beta2) * g * g
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights: magic, d, k, C, mu[d], sd[d], w0[C], w[C][d], V[C][d][k]
    magic = 0x464D3100
    out = struct.pack("<4i", magic, d, K, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += w0.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine (label-fm) for label tasks: ./infer weights.bin in.rec N
 * Input: d bytes (ordinal 0..16). Output: one byte class index (argmax).
 * Weights: magic 0x464D3100, int32 d, k, C; float32 mu[d], sd[d], w0[C], w[C][d], V[C][d][k]. */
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
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expect = 16L + 4L * (2L * d + C + (long)C * d + (long)C * d * K);
    if (nw != expect) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expect); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *w0 = sd + d;
    const float *w = w0 + C;
    const float *V = w + (long)C * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *zV = malloc(sizeof(float) * C * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score: z_j = (x_j - mu_j) / sd_j
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mu[j]) / sd[j];
        }

        // Linear part: scores_c = w0_c + sum_j z_j * w_{c,j}
        for (int c = 0; c < C; c++) {
            scores[c] = w0[c];
            for (int j = 0; j < d; j++) {
                scores[c] += z[j] * w[(long)c * d + j];
            }
        }

        // Interaction part: 0.5 * sum_f ( (sum_j z_j V_{c,j,f})^2 - sum_j z_j^2 V_{c,j,f}^2 )
        for (int c = 0; c < C; c++) {
            for (int f = 0; f < K; f++) {
                float sum_zV = 0.0f, sum_z2V2 = 0.0f;
                for (int j = 0; j < d; j++) {
                    float Vcjf = V[((long)c * d + j) * K + f];
                    float zj = z[j];
                    sum_zV += zj * Vcjf;
                    sum_z2V2 += zj * zj * Vcjf * Vcjf;
                }
                scores[c] += 0.5f * (sum_zV * sum_zV - sum_z2V2);
            }
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```