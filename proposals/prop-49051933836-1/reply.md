```hypothesis
We propose "label-rnn": a small Elman RNN with character embeddings (dim 32) and hidden size 32. It processes the 16-byte context sequentially, capturing long-range dependencies that n-grams and fixed-window MLPs miss. With ~30k parameters, it fits the 24k training set. It should beat Kneser-Ney (dev 0.5157); if dev accuracy < 0.50, the capacity is insufficient.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (fixed after tuning on last 20% of train.in)
EMBED_DIM = 32
HIDDEN_DIM = 32
BATCH = 64
LR = 1e-3
EPOCHS = 50
SEED = 1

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
    d = card["input"]["bytes"]  # 16
    C = card["classes"]  # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    
    rng = np.random.default_rng(SEED)
    
    # Initialize parameters
    E = rng.uniform(-0.1, 0.1, (256, EMBED_DIM)).astype(np.float32)
    W_x = rng.uniform(-0.1, 0.1, (EMBED_DIM, HIDDEN_DIM)).astype(np.float32)
    W_h = rng.uniform(-0.1, 0.1, (HIDDEN_DIM, HIDDEN_DIM)).astype(np.float32)
    b_h = np.zeros(HIDDEN_DIM, np.float32)
    W_out = rng.uniform(-0.1, 0.1, (HIDDEN_DIM, C)).astype(np.float32)
    b_out = np.zeros(C, np.float32)
    
    params = [E, W_x, W_h, b_h, W_out, b_out]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]  # (B, d)
            yy = y[idx]  # (B,)
            B = len(yy)
            
            # Forward pass: store h at each step
            h = np.zeros((B, HIDDEN_DIM), np.float32)
            hs = [h.copy()]  # h_0
            x_embs = []  # list of (B, EMBED_DIM)
            for step in range(d):
                x_emb = E[x[:, step]]  # (B, EMBED_DIM)
                x_embs.append(x_emb)
                # h = tanh(x_emb @ W_x + h @ W_h + b_h)
                h = np.tanh(x_emb @ W_x + h @ W_h + b_h)
                hs.append(h.copy())
            
            # Output logits
            logits = hs[-1] @ W_out + b_out  # (B, C)
            # Softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            dlogits = probs
            dlogits[np.arange(B), yy] -= 1.0
            dlogits /= B
            
            # Backward pass
            dW_out = hs[-1].T @ dlogits
            db_out = dlogits.sum(axis=0)
            dh = dlogits @ W_out.T  # (B, HIDDEN_DIM)
            
            dE = np.zeros_like(E)
            dW_x = np.zeros_like(W_x)
            dW_h = np.zeros_like(W_h)
            db_h = np.zeros_like(b_h)
            
            for step in reversed(range(d)):
                h_prev = hs[step]
                h_cur = hs[step+1]
                x_emb = x_embs[step]
                # h_cur = tanh(x_emb @ W_x + h_prev @ W_h + b_h)
                dtanh = dh * (1 - h_cur * h_cur)  # (B, H)
                # gradients for this step
                dW_x += x_emb.T @ dtanh
                dW_h += h_prev.T @ dtanh
                db_h += dtanh.sum(axis=0)
                dx_emb = dtanh @ W_x.T
                dh_prev = dtanh @ W_h.T
                # accumulate embedding gradients
                np.add.at(dE, x[:, step], dx_emb)
                dh = dh_prev  # for next earlier step
            
            grads = [dE, dW_x, dW_h, db_h, dW_out, db_out]
            
            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1**t)
                v_hat = v[i] / (1 - beta2**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)
    
    # Write weights
    magic = 0x524E4E31  # "RNN1"
    out = struct.pack("<5i", magic, d, EMBED_DIM, HIDDEN_DIM, C)
    out += E.astype("<f4").tobytes()
    out += W_x.astype("<f4").tobytes()
    out += W_h.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x524E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 20 + 4L * (256L*E + E*H + H*H + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    
    const float *weights = (const float *)(hd + 5);
    const float *Emb = weights;
    const float *W_x = Emb + 256L * E;
    const float *W_h = W_x + E * H;
    const float *b_h = W_h + H * H;
    const float *W_out = b_h + H;
    const float *b_out = W_out + H * C;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *tmp = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *emb = Emb + (long)xi[step] * E;
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int e = 0; e < E; e++) sum += emb[e] * W_x[(long)e * H + j];
                for (int hh = 0; hh < H; hh++) sum += h[hh] * W_h[(long)hh * H + j];
                tmp[j] = tanhf(sum);
            }
            memcpy(h, tmp, H * sizeof(float));
        }
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[(long)j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    
    free(h); free(tmp); free(logits);
    if (x) free(x);
    return 0;
}
```