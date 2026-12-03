```hypothesis
Family: label-embedmlp (shared character embeddings + positional encoding + 2-layer ReLU MLP).
Why: Kneser-Ney excels at n-gram statistics but cannot share strength across positions. Shared embeddings let the model learn character identities once and reuse them at all 16 positions, while positional encodings mark order. A small ReLU MLP (512→128→65) captures nonlinear interactions. This architecture mirrors the Bengio 2003 neural LM but with modern initialization and Adam, and should surpass Kneser-Ney's 0.5157 on 24k samples.
Failure signal: If dev accuracy < 0.45, the shared-embedding hypothesis is wrong for this context length or the MLP is too small.
```
```python
"""label-embedmlp: shared character embeddings + positional encoding + 2-layer ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
EMB_DIM = 32
HIDDEN_DIM = 128
MAGIC = 0x454D4245  # 'EMBE' little-endian

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    class_chars = card["class_chars"]
    
    byte_to_class = np.full(256, -1, dtype=np.int32)
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx
    
    X_raw = records(sys.argv[2])
    y_raw = records(sys.argv[3])
    
    n = len(X_raw)
    assert len(y_raw) == n
    assert d == 16
    
    X = np.zeros((n, d), dtype=np.int32)
    y = np.zeros(n, dtype=np.int32)
    for i in range(n):
        for j, b in enumerate(X_raw[i]):
            cls = byte_to_class[b]
            X[i, j] = 0 if cls == -1 else cls
        cls = byte_to_class[y_raw[i][0]]
        y[i] = 0 if cls == -1 else cls
    
    rng = np.random.default_rng(SEED)
    
    emb = rng.normal(0, math.sqrt(1.0 / C), size=(C, EMB_DIM)).astype(np.float32)
    pos_emb = rng.normal(0, math.sqrt(1.0 / d), size=(d, EMB_DIM)).astype(np.float32)
    fan_in = d * EMB_DIM
    W1 = rng.normal(0, math.sqrt(2.0 / fan_in), size=(fan_in, HIDDEN_DIM)).astype(np.float32)
    b1 = np.zeros(HIDDEN_DIM, dtype=np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / HIDDEN_DIM), size=(HIDDEN_DIM, C)).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)
    
    params = [emb, pos_emb, W1, b1, W2, b2]
    adam_m = [np.zeros_like(p) for p in params]
    adam_v = [np.zeros_like(p) for p in params]
    
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    
    for epoch in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, BATCH):
            idx = order[start:start + BATCH]
            B = len(idx)
            x_idx = X[idx]
            y_batch = y[idx]
            
            x_emb = emb[x_idx] + pos_emb[None, :, :]
            x_flat = x_emb.reshape(B, -1)
            
            h_pre = x_flat @ W1 + b1
            h = np.maximum(h_pre, 0)
            logits = h @ W2 + b2
            
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), y_batch] -= 1.0
            grad_logits = probs / B
            
            grad_W2 = h.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_h = grad_logits @ W2.T
            grad_h_pre = grad_h * (h_pre > 0)
            grad_W1 = x_flat.T @ grad_h_pre + L2 * W1
            grad_b1 = grad_h_pre.sum(axis=0)
            grad_x_flat = grad_h_pre @ W1.T
            grad_x_emb = grad_x_flat.reshape(B, d, EMB_DIM)
            
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, x_idx.reshape(-1), grad_x_emb.reshape(-1, EMB_DIM))
            grad_pos_emb = grad_x_emb.sum(axis=0)
            
            grads = [grad_emb, grad_pos_emb, grad_W1, grad_b1, grad_W2, grad_b2]
            
            t += 1
            beta1, beta2 = 0.9, 0.999
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = adam_m[i], adam_v[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    
    out = bytearray()
    out += struct.pack("<5I", MAGIC, d, EMB_DIM, HIDDEN_DIM, C)
    for p in params:
        out += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-embedmlp inference: shared embeddings + positional + 2-layer MLP.
 * ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte class index. */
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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static int8_t byte_to_class[256];

static void init_byte_to_class() {
    for (int i = 0; i < 256; i++) byte_to_class[i] = -1;
    const unsigned char cls[65] = {
        '\n', ' ', '!', '$', '&', '\'', ',', '-', '.', '3', ':', ';', '?',
        'A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y','Z',
        'a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p','q','r','s','t','u','v','w','x','y','z'
    };
    for (int i = 0; i < 65; i++) byte_to_class[cls[i]] = i;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    init_byte_to_class();
    
    long nw, nx = 0;
    long N = atol(argv[3]);
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x454D4245) { fprintf(stderr, "bad weights magic\n"); return 3; }
    
    int d = hd[1];
    int E = hd[2];
    int H = hd[3];
    int C = hd[4];
    
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    
    long expected = 20 + 4L * ((long)C * E + (long)d * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    
    const float *ptr = (const float *)(hd + 5);
    const float *emb = ptr; ptr += (long)C * E;
    const float *pos_emb = ptr; ptr += (long)d * E;
    const float *W1 = ptr; ptr += (long)d * E * H;
    const float *b1 = ptr; ptr += H;
    const float *W2 = ptr; ptr += (long)H * C;
    const float *b2 = ptr;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    long pos = 0;
    
    float *x_emb = (float *)malloc(sizeof(float) * d * E);
    float *h_pre = (float *)malloc(sizeof(float) * H);
    float *h = (float *)malloc(sizeof(float) * H);
    float *logits = (float *)malloc(sizeof(float) * C);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        for (int j = 0; j < d; j++) {
            int cls = byte_to_class[xi[j]];
            if (cls < 0) cls = 0;
            const float *e = emb + (long)cls * E;
            const float *pe = pos_emb + (long)j * E;
            float *dst = x_emb + (long)j * E;
            for (int k = 0; k < E; k++) dst[k] = e[k] + pe[k];
        }
        
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) sum += x_emb[v] * W1[(long)v * H + u];
            h_pre[u] = sum;
            h[u] = sum > 0.0f ? sum : 0.0f;
        }
        
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(long)u * C + c];
            logits[c] = sum;
        }
        
        unsigned char best = 0;
        float best_val = logits[0];
        for (int c = 1; c < C; c++) if (logits[c] > best_val) { best_val = logits[c]; best = (unsigned char)c; }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```