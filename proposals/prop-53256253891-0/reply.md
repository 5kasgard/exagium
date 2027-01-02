```hypothesis
Factorization Machines (FM) model pairwise feature interactions via low-rank factorization, which suits the 8x8 pixel grid where local correlations matter. With a small latent dimension (k=8) and shared factors across classes, the model stays compact (≈6k parameters) and fast (O(C·d·k) per item). Expect dev accuracy >0.98 (beating GBT's 0.979) at lower instruction count; if accuracy ≤0.979 or instructions exceed GBT, the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on tuning split, last 20% of train.in)
K = 8                # latent dimension
SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
EPOCHS = 100
NORM = 16.0          # pixel max value

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]

    # Normalize to [0,1]
    Xf = X.astype(np.float32) / NORM

    rng = np.random.default_rng(SEED)
    # Parameters: w0[C], W[d,C], V[C,d,K]
    w0 = np.zeros(C, np.float32)
    W = rng.normal(0, 0.01, (d, C)).astype(np.float32)
    V = rng.normal(0, 0.01, (C, d, K)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = np.zeros_like(w0), np.zeros_like(w0)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = Xf[idx]          # (B, d)
            yb = y[idx]           # (B,)
            B = len(yb)

            # Forward
            # Linear part: w0 + xb @ W  -> (B, C)
            scores = w0 + xb @ W

            # FM interaction part per class
            # For each class c: 0.5 * ( (sum_i V[c,i] * x_i)^2 - sum_i (V[c,i] * x_i)^2 )
            # Compute for all classes at once using einsum
            # V: (C, d, K), xb: (B, d) -> Vx: (B, C, K)
            Vx = np.einsum('b d, c d k -> b c k', xb, V)   # (B, C, K)
            sum_Vx = Vx.sum(axis=2)                         # (B, C)
            sum_sq_Vx = (Vx**2).sum(axis=2)                 # (B, C)
            interaction = 0.5 * (sum_Vx**2 - sum_sq_Vx)     # (B, C)
            scores += interaction

            # Softmax cross-entropy gradient
            max_s = scores.max(axis=1, keepdims=True)
            exp_s = np.exp(scores - max_s)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_scores = probs / B                         # (B, C)

            # Gradients
            grad_w0 = grad_scores.sum(axis=0)               # (C,)
            grad_W = xb.T @ grad_scores                     # (d, C)

            # Gradient for V: dL/dV[c,i,k] = sum_b grad_scores[b,c] * xb[b,i] * (sum_Vx[b,c,k] - Vx[b,c,k])
            # sum_Vx: (B, C, K), Vx: (B, C, K) -> diff: (B, C, K)
            diff = sum_Vx[:, :, np.newaxis] - Vx            # (B, C, K)
            # Multiply by grad_scores (B, C, 1) and xb (B, d, 1)
            grad_V = np.einsum('b c k, b c, b d -> c d k', diff, grad_scores, xb)  # (C, d, K)

            # L2 regularization
            grad_W += L2 * W
            grad_V += L2 * V

            t += 1
            # Adam update
            def adam_step(param, grad, m, v):
                m *= beta1; m += (1-beta1) * grad
                v *= beta2; v += (1-beta2) * grad * grad
                m_hat = m / (1 - beta1**t)
                v_hat = v / (1 - beta2**t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

            adam_step(w0, grad_w0, m_w0, v_w0)
            adam_step(W, grad_W, m_W, v_W)
            adam_step(V, grad_V, m_V, v_V)

    # Save weights
    MAGIC = 0x464D3101  # "FM1" + version
    out = struct.pack("<4i", MAGIC, d, K, C)
    out += w0.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3101) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L*(C + (long)d*C + (long)C*d*K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *w0 = (const float *)(hd + 4);
    const float *W = w0 + C;
    const float *V = W + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *Vx = malloc(sizeof(float) * C * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part
        for (int c = 0; c < C; c++) {
            scores[c] = w0[c];
            for (int j = 0; j < d; j++)
                scores[c] += W[(long)j * C + c] * (xi[j] / 16.0f);
        }

        // FM interaction per class
        for (int c = 0; c < C; c++) {
            // Vx[c,k] = sum_j V[c,j,k] * x_j
            for (int kk = 0; kk < K; kk++) Vx[c*K + kk] = 0.0f;
            for (int j = 0; j < d; j++) {
                float xj = xi[j] / 16.0f;
                const float *Vcj = V + ((long)c * d + j) * K;
                for (int kk = 0; kk < K; kk++)
                    Vx[c*K + kk] += Vcj[kk] * xj;
            }
            float sum_Vx = 0.0f, sum_sq_Vx = 0.0f;
            for (int kk = 0; kk < K; kk++) {
                float v = Vx[c*K + kk];
                sum_Vx += v;
                sum_sq_Vx += v * v;
            }
            scores[c] += 0.5f * (sum_Vx * sum_Vx - sum_sq_Vx);
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```