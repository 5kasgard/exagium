```hypothesis
Family: label-pembed (Positional Embedding MLP). Learns a 32-dim embedding for each of the 65 characters at each of the 16 context positions, feeds the concatenated 512-dim vector through a 128-unit ReLU layer to predict the next character. Character embeddings generalize across semantically similar tokens (e.g., letters) and the positional structure captures longer-range dependencies than n-grams. Beats Kneser-Ney (0.5157) by modeling 16-byte context non-linearly at ~50k FLOPs/item. Fails if dev accuracy ≤ 0.51.
```
```python
import json, math, struct, sys
import numpy as np

D = 32
H = 128
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 128
EPOCHS = 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_byte_to_class(class_chars):
    mapping = np.full(256, -1, dtype=np.int32)
    for idx, ch in enumerate(class_chars):
        mapping[ord(ch)] = idx
    return mapping

def main():
    card = json.load(open(sys.argv[1]))
    class_chars = card["class_chars"]
    C = card["classes"]
    d = card["input"]["bytes"]
    
    byte_to_class = build_byte_to_class(class_chars)
    
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_bytes = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    
    X = byte_to_class[X_bytes]
    y = byte_to_class[y_bytes]
    
    assert np.all(X >= 0), "Unknown byte in input"
    assert np.all(y >= 0), "Unknown byte in target"
    
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    
    E = rng.normal(0, 0.01, size=(d, C, D)).astype(np.float32)
    W1 = rng.normal(0, math.sqrt(2.0 / (d * D)), size=(d * D, H)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / H), size=(H, C)).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)
    
    params = [E, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            B = len(idx)
            
            emb = np.empty((B, d, D), dtype=np.float32)
            for j in range(d):
                emb[:, j, :] = E[j, x_batch[:, j], :]
            h_in = emb.reshape(B, d * D)
            
            hidden_pre = h_in @ W1 + b1
            hidden = np.maximum(hidden_pre, 0)
            
            logits = hidden @ W2 + b2
            
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            
            grad_logits = probs
            grad_logits[np.arange(B), y_batch] -= 1.0
            grad_logits /= B
            
            grad_W2 = hidden.T @ grad_logits
            grad_b2 = grad_logits.sum(axis=0)
            
            grad_hidden = grad_logits @ W2.T
            grad_hidden[hidden_pre <= 0] = 0
            
            grad_W1 = h_in.T @ grad_hidden
            grad_b1 = grad_hidden.sum(axis=0)
            
            grad_h_in = grad_hidden @ W1.T
            grad_emb = grad_h_in.reshape(B, d, D)
            
            grad_E = np.zeros_like(E)
            for j in range(d):
                np.add.at(grad_E[j], x_batch[:, j], grad_emb[:, j, :])
            
            grad_E += L2 * E
            grad_W1 += L2 * W1
            grad_W2 += L2 * W2
            
            grads = [grad_E, grad_W1, grad_b1, grad_W2, grad_b2]
            
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)
    
    magic = 0x50454D31
    out = struct.pack("<5i", magic, d, D, H, C)
    out += E.astype("<f4").tobytes()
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

static int8_t byte_to_class[256];

static void init_byte_to_class() {
    for (int i = 0; i < 256; i++) byte_to_class[i] = -1;
    byte_to_class['\n'] = 0;
    byte_to_class[' '] = 1;
    byte_to_class['!'] = 2;
    byte_to_class['$'] = 3;
    byte_to_class['&'] = 4;
    byte_to_class['\''] = 5;
    byte_to_class[','] = 6;
    byte_to_class['-'] = 7;
    byte_to_class['.'] = 8;
    byte_to_class['3'] = 9;
    byte_to_class[':'] = 10;
    byte_to_class[';'] = 11;
    byte_to_class['?'] = 12;
    for (int i = 0; i < 26; i++) byte_to_class['A' + i] = 13 + i;
    for (int i = 0; i < 26; i++) byte_to_class['a' + i] = 39 + i;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    init_byte_to_class();
    
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x50454D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    
    long expected = 20 + 4L * ((long)d * C * D + (long)d * D * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    
    const float *p = (const float *)(hd + 5);
    const float *E = p; p += (long)d * C * D;
    const float *W1 = p; p += (long)d * D * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += (long)H * C;
    const float *b2 = p;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_concat = malloc(sizeof(float) * d * D);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        for (int j = 0; j < d; j++) {
            int cls = byte_to_class[xi[j]];
            if (cls < 0) { fprintf(stderr, "unknown byte %d at pos %d\n", xi[j], j); return 3; }
            const float *e = E + ((long)j * C + cls) * D;
            memcpy(emb_concat + j * D, e, D * sizeof(float));
        }
        
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int idx = 0; idx < d * D; idx++) {
                sum += emb_concat[idx] * W1[(long)idx * H + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W2[(long)h * C + c];
            }
            logits[c] = sum;
        }
        
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    
    return 0;
}
```