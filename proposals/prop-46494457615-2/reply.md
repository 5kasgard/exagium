```hypothesis
Family: label-fm (factorization machine). Character-level prediction benefits from pairwise interactions between context positions (e.g., "th" -> "e"). A factorization machine with low-rank embeddings (K=4) captures these interactions with ~1.3M parameters, adding modest compute over linear models. If dev accuracy does not exceed label-linear (0.3375), it suggests pairwise interactions are insufficient or the rank is too small for this task.
```
```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (tuned on last 20% of train)
K = 4
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 20

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    
    # Initialize parameters
    linear = rng.normal(0, 0.01, size=(d, 256, C)).astype(np.float32)
    inter = rng.normal(0, 0.01, size=(d, 256, K, C)).astype(np.float32)
    
    # Adam state
    m_linear = np.zeros_like(linear)
    v_linear = np.zeros_like(linear)
    m_inter = np.zeros_like(inter)
    v_inter = np.zeros_like(inter)
    t = 0
    
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            B = xb.shape[0]
            
            # Forward pass
            linear_scores = np.zeros((B, C), dtype=np.float32)
            sum_vec = np.zeros((B, K, C), dtype=np.float32)
            sum_sq = np.zeros((B, K, C), dtype=np.float32)
            for j in range(d):
                linear_scores += linear[j, xb[:, j], :]
                v = inter[j, xb[:, j], :, :]
                sum_vec += v
                sum_sq += v * v
            inter_term = 0.5 * np.sum(sum_vec * sum_vec - sum_sq, axis=1)
            scores = linear_scores + inter_term
            
            # Softmax cross-entropy gradient
            max_scores = np.max(scores, axis=1, keepdims=True)
            exp_scores = np.exp(scores - max_scores)
            probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B
            
            # Backprop
            grad_linear = np.zeros_like(linear)
            grad_inter = np.zeros_like(inter)
            for j in range(d):
                np.add.at(grad_linear[j], xb[:, j], probs)
                v = inter[j, xb[:, j], :, :]
                factor = probs[:, None, :] * (sum_vec - v)
                np.add.at(grad_inter[j], xb[:, j], factor)
            
            # L2 regularization
            grad_linear += L2 * linear
            grad_inter += L2 * inter
            
            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            m_linear = beta1 * m_linear + (1 - beta1) * grad_linear
            v_linear = beta2 * v_linear + (1 - beta2) * (grad_linear * grad_linear)
            m_hat = m_linear / (1 - beta1 ** t)
            v_hat = v_linear / (1 - beta2 ** t)
            linear -= LR * m_hat / (np.sqrt(v_hat) + eps)
            
            m_inter = beta1 * m_inter + (1 - beta1) * grad_inter
            v_inter = beta2 * v_inter + (1 - beta2) * (grad_inter * grad_inter)
            m_hat = m_inter / (1 - beta1 ** t)
            v_hat = v_inter / (1 - beta2 ** t)
            inter -= LR * m_hat / (np.sqrt(v_hat) + eps)
    
    # Write weights.bin
    magic = 0x464D3130  # "FM10"
    out = struct.pack("<4i", magic, d, K, C)
    out += linear.astype("<f4").tobytes()
    out += inter.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad class count\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * C + (long)d * 256 * K * C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *inter = linear + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_vec = malloc(sizeof(float) * K);
    float *sum_sq = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float best_score = -1e30f;
        unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            float linear_sum = 0.0f;
            for (int kk = 0; kk < K; kk++) { sum_vec[kk] = 0.0f; sum_sq[kk] = 0.0f; }
            for (int j = 0; j < d; j++) {
                int v = xi[j];
                linear_sum += linear[((long)j * 256 + v) * C + c];
                const float *vptr = inter + (((long)j * 256 + v) * K + 0) * C + c;
                for (int kk = 0; kk < K; kk++) {
                    float w = vptr[kk * C];
                    sum_vec[kk] += w;
                    sum_sq[kk] += w * w;
                }
            }
            float inter_term = 0.0f;
            for (int kk = 0; kk < K; kk++) {
                inter_term += sum_vec[kk] * sum_vec[kk] - sum_sq[kk];
            }
            inter_term *= 0.5f;
            float score = linear_sum + inter_term;
            if (score > best_score) { best_score = score; best_class = (unsigned char)c; }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```