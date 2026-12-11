```hypothesis
Family: label-tied-embed (shared character embeddings across context positions + 1-hidden-layer MLP).
Why: Weight tying across the 16 context positions learns distributed character representations that generalize across positions, while concatenation preserves order. The hidden ReLU layer captures non-linear n-gram interactions. This mirrors the Bengio 2003 neural language model but with tied input embeddings—a strong inductive bias for character-level sequences that Kneser-Ney lacks.
Failure signal: dev accuracy ≤ 0.5157 (label-kn) or inference cost > 5× label-linear.
```

```python
import json, math, struct, sys
import numpy as np

EMB_DIM = 32
HIDDEN_DIM = 128
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    assert d == 16 and C == 65
    
    rng = np.random.default_rng(SEED)
    
    emb = (rng.normal(0, 0.01, (256, EMB_DIM))).astype(np.float32)
    scale = math.sqrt(6.0 / (d * EMB_DIM))
    W1 = (rng.uniform(-scale, scale, (d * EMB_DIM, HIDDEN_DIM))).astype(np.float32)
    b1 = np.zeros(HIDDEN_DIM, np.float32)
    scale = math.sqrt(6.0 / HIDDEN_DIM)
    W2 = (rng.uniform(-scale, scale, (HIDDEN_DIM, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    
    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_bytes[idx]
            yy = y[idx]
            B = x.shape[0]
            
            x_emb = emb[x].reshape(B, -1)
            h_pre = x_emb @ W1 + b1
            h = np.maximum(h_pre, 0)
            logits = h @ W2 + b2
            
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), yy] -= 1.0
            grad_logits /= B
            
            grad_W2 = h.T @ grad_logits
            grad_b2 = grad_logits.sum(axis=0)
            grad_h = grad_logits @ W2.T
            grad_h_pre = grad_h * (h_pre > 0)
            grad_W1 = x_emb.T @ grad_h_pre
            grad_b1 = grad_h_pre.sum(axis=0)
            grad_x_emb = (grad_h_pre @ W1.T).reshape(B, d, EMB_DIM)
            
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                np.add.at(grad_emb, x[:, j], grad_x_emb[:, j, :])
            
            grad_W1 += L2 * W1
            grad_W2 += L2 * W2
            
            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    
    magic = 0x53454D31
    out = struct.pack("<5i", magic, d, EMB_DIM, HIDDEN_DIM, C)
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x53454D31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E != 32 || H != 128) {
        fprintf(stderr, "unexpected architecture: d=%d E=%d H=%d C=%d\n", d, E, H, C);
        return 3;
    }
    long expected = 20 + 4L * (256L*E + (long)d*E*H + H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    
    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + 256L * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(sizeof(float) * d * E);
    float *h_pre = malloc(sizeof(float) * H);
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * E;
            float *dst = x_emb + j * E;
            memcpy(dst, e, sizeof(float) * E);
        }
        
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) {
                sum += x_emb[v] * W1[(long)v * H + u];
            }
            h_pre[u] = sum;
            h[u] = sum > 0.0f ? sum : 0.0f;
        }
        
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) {
                sum += h[u] * W2[(long)u * C + c];
            }
            logits[c] = sum;
        }
        
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```