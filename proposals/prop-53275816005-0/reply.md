```hypothesis
label-quad: Discriminative quadratic classifier (per-class quadratic forms + linear + bias).
Pixel-pair interactions (strokes, corners) are critical for 8x8 digits; linear models miss them.
Per-class quadratic forms give 10x capacity over shared quadratic (which is unidentifiable)
while staying small (~21K params). Expect >0.980 accuracy at ~25K Ir/item, beating
label-gbdt (0.9791, 41K Ir/item). Failure: accuracy <= 0.975 or Ir/item > 50K.
```
```python
import json, math, struct, sys
import numpy as np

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
    d = X.shape[1]
    rng = np.random.default_rng(SEED)
    
    # Normalize per feature
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    inv_sd = 1.0 / sd
    Z = (X.astype(np.float32) - mu) * inv_sd  # (n, d)
    
    n = Z.shape[0]
    tri = d * (d + 1) // 2
    
    # Parameters: per-class quadratic (full symmetric during training), linear, bias
    A = np.zeros((C, d, d), np.float32)
    W = (rng.uniform(-1, 1, (C, d)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    
    # Adam state
    m_A, v_A = np.zeros_like(A), np.zeros_like(A)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_b, v_b = np.zeros_like(b), np.zeros_like(b)
    t = 0
    
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            f = Z[idx]  # (B, d)
            yy = y[idx]  # (B,)
            B = f.shape[0]
            
            # Quadratic scores per class
            quad = np.zeros((B, C), np.float32)
            for c in range(C):
                Af = f @ A[c]
                quad[:, c] = np.sum(f * Af, axis=1)
            
            lin = f @ W.T + b
            scores = quad + lin
            
            # Softmax gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grads = probs / B  # (B, C)
            
            # Gradients with L2
            grad_W = grads.T @ f + L2 * W
            grad_b = grads.sum(axis=0) + L2 * b
            f_outer = f[:, :, None] * f[:, None, :]  # (B, d, d)
            grad_A = np.einsum('bc,bij->cij', grads, f_outer) + L2 * A
            
            t += 1
            for param, grad, m, v in [(W, grad_W, m_W, v_W), (b, grad_b, m_b, v_b), (A, grad_A, m_A, v_A)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    
    # Pack upper triangular per class
    A_packed = np.zeros((C, tri), np.float32)
    for c in range(C):
        idx = 0
        for i in range(d):
            for j in range(i, d):
                A_packed[c, idx] = A[c, i, j]
                idx += 1
    
    # Export: magic, d, C, tri; mu[d], inv_sd[d], A_packed[C*tri], W[C*d], b[C]
    magic = 0x51554144  # "QUAD"
    out = struct.pack("<4i", magic, d, C, tri)
    out += mu.astype("<f4").tobytes()
    out += inv_sd.astype("<f4").tobytes()
    out += A_packed.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    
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
    if (nw < 16 || hd[0] != 0x51554144) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], tri = hd[3];
    if (d != 64 || C != 10 || tri != d*(d+1)/2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected_floats = 2L*d + C*tri + C*d + C;
    if (nw != 16 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }
    
    const float *mu = (const float *)(hd + 4);
    const float *inv_sd = mu + d;
    const float *A_packed = inv_sd + d;
    const float *W = A_packed + C * tri;
    const float *b = W + C * d;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *f = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        for (int j = 0; j < d; j++) f[j] = (xi[j] - mu[j]) * inv_sd[j];
        
        for (int c = 0; c < C; c++) {
            float score = b[c];
            const float *Ac = A_packed + c * tri;
            int idx = 0;
            for (int i = 0; i < d; i++) {
                for (int j = i; j < d; j++) {
                    float a = Ac[idx++];
                    float prod = f[i] * f[j];
                    score += (i == j) ? a * prod : 2.0f * a * prod;
                }
            }
            const float *Wc = W + c * d;
            for (int j = 0; j < d; j++) score += Wc[j] * f[j];
            scores[c] = score;
        }
        
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```