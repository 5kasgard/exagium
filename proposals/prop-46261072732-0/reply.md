```hypothesis
Factorization Machine (FM) with 4-dimensional embeddings captures pairwise feature interactions
efficiently via factorized parameters. The Adult dataset mixes ordinal (quantile-binned) and
categorical features where interactions (e.g., education×occupation) are known to matter.
FM adds only O(d·k) inference cost (d=14 cols, k=4) over linear, so ~2-3× label-linear's
719 Ir/item. If dev accuracy ≤0.8524 (label-linear), interactions aren't helping or k=4 is
too small; if >0.856 with Ir/item <2500, it dominates the Pareto frontier.
```
```python
import json, math, struct, sys
import numpy as np

FM_DIM = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100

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
    types = card["input"]["types"]
    rng = np.random.default_rng(SEED)
    
    enc = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
        enc.append(E)
    
    Z_list = [E[X[:, j]] for j, E in enumerate(enc)]
    Z = np.concatenate(Z_list, axis=1).astype(np.float32)
    n, k = Z.shape
    
    w = np.zeros(k, dtype=np.float32)
    V = (rng.normal(0, 0.01, (k, FM_DIM))).astype(np.float32)
    w0 = np.float32(0.0)
    
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Zb = Z[idx]
            yb = y[idx].astype(np.float32)
            
            linear = Zb @ w + w0
            ZV = Zb @ V
            ZV2 = (Zb*Zb) @ (V*V)
            interaction = 0.5 * np.sum(ZV*ZV - ZV2, axis=1)
            logits = linear + interaction
            sig = 1.0 / (1.0 + np.exp(-logits))
            g = sig - yb
            
            dw0 = g.sum()
            dw = Zb.T @ g + L2 * w
            term1 = Zb.T @ (g[:,None] * ZV)
            sum_g_Z2 = (Zb*Zb).T @ g
            term2 = V * sum_g_Z2[:,None]
            dV = term1 - term2 + L2 * V
            
            t += 1
            m_w0 = beta1 * m_w0 + (1-beta1) * dw0
            v_w0 = beta2 * v_w0 + (1-beta2) * dw0 * dw0
            w0 -= LR * (m_w0 / (1 - beta1**t)) / (np.sqrt(v_w0 / (1 - beta2**t)) + eps)
            
            m_w = beta1 * m_w + (1-beta1) * dw
            v_w = beta2 * v_w + (1-beta2) * dw * dw
            w -= LR * (m_w / (1 - beta1**t)) / (np.sqrt(v_w / (1 - beta2**t)) + eps)
            
            m_V = beta1 * m_V + (1-beta1) * dV
            v_V = beta2 * v_V + (1-beta2) * dV * dV
            V -= LR * (m_V / (1 - beta1**t)) / (np.sqrt(v_V / (1 - beta2**t)) + eps)
    
    T_list = []
    offset = 0
    for j, E in enumerate(enc):
        k_j = E.shape[1]
        w_j = w[offset:offset+k_j]
        V_j = V[offset:offset+k_j]
        offset += k_j
        lin = E @ w_j
        emb = E @ V_j
        T_j = np.concatenate([lin[:,None], emb], axis=1).astype(np.float32)
        T_list.append(T_j)
    
    out = struct.pack("<5i", 0x464D3100, d, FM_DIM, 0, 0)
    for T_j in T_list:
        out += T_j.tobytes()
    out += struct.pack("<f", float(w0))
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
    if (nw < 20 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], fm_dim = hd[2];
    if (d < 1 || d > 256 || fm_dim < 1 || fm_dim > 16) { fprintf(stderr, "bad dims\n"); return 3; }
    int W = 1 + fm_dim;
    long expected = 20 + 4L * d * 256 * W + 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    
    const float *T = (const float *)(hd + 5);
    const float *bias_ptr = T + (long)d * 256 * W;
    float bias = *bias_ptr;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = calloc(fm_dim, sizeof(float));
    float *emb_sq_sum = calloc(fm_dim, sizeof(float));
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float linear_sum = bias;
        for (int fm = 0; fm < fm_dim; fm++) {
            emb_sum[fm] = 0.0f;
            emb_sq_sum[fm] = 0.0f;
        }
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            linear_sum += t[0];
            for (int fm = 0; fm < fm_dim; fm++) {
                float v = t[1 + fm];
                emb_sum[fm] += v;
                emb_sq_sum[fm] += v * v;
            }
        }
        float interaction = 0.0f;
        for (int fm = 0; fm < fm_dim; fm++) {
            interaction += emb_sum[fm] * emb_sum[fm] - emb_sq_sum[fm];
        }
        float score = linear_sum + 0.5f * interaction;
        unsigned char out = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```