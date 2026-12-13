```hypothesis
Family: label-ngram-embed. A discriminative neural n-gram model that represents each 16-byte context as a sum of hashed n-gram embeddings (orders 1–5) followed by a linear output layer. It generalizes better than count-based Kneser-Ney by learning distributed n-gram representations optimized directly for next-character prediction, while retaining fast inference via fixed-size hash tables. Failure to exceed 0.5157 dev accuracy would indicate that interpolation and discounting in KN capture the statistics of this dataset more effectively than learned embeddings at this scale.
```
```python
import json, struct, sys, math
import numpy as np

SEED = 1
MAX_N = 5
EMBED_DIM = 32
HASH_SIZE = 131072
LR = 3e-3
EPOCHS = 20
BATCH_SIZE = 256
L2 = 1e-4

def fnv1a_32(data):
    h = 0x811c9dc5
    for b in data:
        h ^= b
        h = (h * 0x01000193) & 0xffffffff
    return h

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def extract_ngram_hashes(ctx, max_n, hash_size):
    hashes = []
    L = len(ctx)
    for n in range(1, max_n+1):
        for i in range(L - n + 1):
            hashes.append(fnv1a_32(ctx[i:i+n]) % hash_size)
    return np.array(hashes, dtype=np.int32)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    
    train_ctxs = records(sys.argv[2])
    train_targets = records(sys.argv[3])
    y = np.array([t[0] for t in train_targets], dtype=np.int64)
    n = len(y)
    
    print(f"Precomputing n-gram hashes for {n} contexts...")
    all_hashes = [extract_ngram_hashes(ctx, MAX_N, HASH_SIZE) for ctx in train_ctxs]
    
    rng = np.random.default_rng(SEED)
    embed = rng.normal(0, 0.01, (HASH_SIZE, EMBED_DIM)).astype(np.float32)
    W = rng.normal(0, 0.01, (EMBED_DIM, C)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    
    m_embed, v_embed = np.zeros_like(embed), np.zeros_like(embed)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_b, v_b = np.zeros_like(b), np.zeros_like(b)
    
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    indices = np.arange(n)
    
    for epoch in range(EPOCHS):
        rng.shuffle(indices)
        total_loss = 0.0
        for start in range(0, n, BATCH_SIZE):
            batch_idx = indices[start:start+BATCH_SIZE]
            bs = len(batch_idx)
            
            embed_sum = np.zeros((bs, EMBED_DIM), dtype=np.float32)
            for i, idx in enumerate(batch_idx):
                embed_sum[i] = embed[all_hashes[idx]].sum(axis=0)
            
            logits = embed_sum @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            
            batch_y = y[batch_idx]
            loss = -np.log(probs[np.arange(bs), batch_y] + 1e-12).mean()
            total_loss += loss * bs
            
            grad_logits = probs.copy()
            grad_logits[np.arange(bs), batch_y] -= 1.0
            grad_logits /= bs
            
            grad_W = embed_sum.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum(axis=0)
            grad_embed_sum = grad_logits @ W.T
            
            grad_embed = np.zeros_like(embed)
            for i, idx in enumerate(batch_idx):
                np.add.at(grad_embed, all_hashes[idx], grad_embed_sum[i])
            grad_embed += L2 * embed
            
            t += 1
            for param, grad, m, v in [(embed, grad_embed, m_embed, v_embed),
                                       (W, grad_W, m_W, v_W),
                                       (b, grad_b, m_b, v_b)]:
                m *= beta1; m += (1-beta1) * grad
                v *= beta2; v += (1-beta2) * grad * grad
                m_hat = m / (1 - beta1**t)
                v_hat = v / (1 - beta2**t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)
        
        print(f"Epoch {epoch+1}/{EPOCHS}, loss={total_loss/n:.4f}")
    
    header = struct.pack("<6i", 0x4E47454D, d, MAX_N, EMBED_DIM, HASH_SIZE, C)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(embed.astype("<f4").tobytes())
        f.write(W.astype("<f4").tobytes())
        f.write(b.astype("<f4").tobytes())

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
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static uint32_t fnv1a(const unsigned char *data, int len) {
    uint32_t h = 0x811c9dc5;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= 0x01000193;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x4E47454D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], max_n = hd[2], embed_dim = hd[3], hash_size = hd[4], C = hd[5];
    long expected = 24L + (long)hash_size * embed_dim * 4L + (long)embed_dim * C * 4L + (long)C * 4L;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    
    const float *embed = (const float *)(hd + 6);
    const float *W = embed + (long)hash_size * embed_dim;
    const float *b = W + (long)embed_dim * C;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *embed_sum = malloc(sizeof(float) * embed_dim);
    float *logits = malloc(sizeof(float) * C);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *ctx = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        memset(embed_sum, 0, sizeof(float) * embed_dim);
        
        for (int n = 1; n <= max_n; n++) {
            for (int start = 0; start <= d - n; start++) {
                uint32_t h = fnv1a(ctx + start, n);
                int idx = h % hash_size;
                const float *e = embed + (long)idx * embed_dim;
                for (int j = 0; j < embed_dim; j++) embed_sum[j] += e[j];
            }
        }
        
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < embed_dim; j++) sum += embed_sum[j] * W[(long)j * C + c];
            logits[c] = sum;
        }
        
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```