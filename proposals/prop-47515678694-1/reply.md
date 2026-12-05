```hypothesis
Family: label-concat (concatenated positional embedding MLP). A feedforward neural language model that embeds each of the 16 context bytes independently (32 dims), concatenates them into a 512-dim vector, passes through a 256-unit ReLU hidden layer, and predicts the next character. Unlike label-linear which sums positional embeddings, concatenation preserves position-specific interactions, allowing the model to learn n-gram-like patterns of arbitrary order up to 16. With sufficient capacity (256 hidden units), it should surpass the interpolated Kneser-Ney baseline (0.5157) which is limited by fixed-order n-grams and discounting heuristics. Failure to beat 0.5157 would indicate that 16-byte context requires recurrent or attention mechanisms to capture long-range dependencies beyond what a fixed-window feedforward net can model.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
EMBED_DIM = 32
HIDDEN = 256
LR = 3e-4
L2 = 1e-4
BATCH = 128
SAMPLES = 600000
MAX_EPOCHS = 100
CONTEXT = 16
VOCAB = 256
CLASSES = 65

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
    assert card["input"]["bytes"] == CONTEXT
    assert card["classes"] == CLASSES
    
    X_bytes = b"".join(records(sys.argv[2]))
    y_bytes = b"".join(records(sys.argv[3]))
    N = len(X_bytes) // CONTEXT
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(N, CONTEXT)
    y = np.frombuffer(y_bytes, dtype=np.uint8).astype(np.int64)
    
    rng = np.random.default_rng(SEED)
    
    # Xavier initialization
    scale_emb = math.sqrt(6.0 / (VOCAB + EMBED_DIM))
    emb = rng.uniform(-scale_emb, scale_emb, (VOCAB, EMBED_DIM)).astype(np.float32)
    in_dim = CONTEXT * EMBED_DIM
    scale1 = math.sqrt(6.0 / (in_dim + HIDDEN))
    W1 = rng.uniform(-scale1, scale1, (in_dim, HIDDEN)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    scale2 = math.sqrt(6.0 / (HIDDEN + CLASSES))
    W2 = rng.uniform(-scale2, scale2, (HIDDEN, CLASSES)).astype(np.float32)
    b2 = np.zeros(CLASSES, np.float32)
    
    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    
    n = N
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            B = xb.shape[0]
            
            # Forward
            x_emb = emb[xb].reshape(B, -1)  # (B, 512)
            h_pre = x_emb @ W1 + b1
            h = np.maximum(h_pre, 0)
            logits = h @ W2 + b2
            
            # Softmax cross-entropy
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            dlogits = probs.copy()
            dlogits[np.arange(B), yb] -= 1
            dlogits /= B
            
            # Backprop
            dW2 = h.T @ dlogits
            db2 = dlogits.sum(axis=0)
            dh = dlogits @ W2.T
            dh[h_pre <= 0] = 0
            
            dW1 = x_emb.T @ dh
            db1 = dh.sum(axis=0)
            dx_emb = dh @ W1.T
            
            demb = np.zeros_like(emb)
            dx_emb_3d = dx_emb.reshape(B, CONTEXT, EMBED_DIM)
            for pos in range(CONTEXT):
                idxs = xb[:, pos]
                np.add.at(demb, idxs, dx_emb_3d[:, pos, :])
            
            # L2 on weights
            dW1 += L2 * W1
            dW2 += L2 * W2
            demb += L2 * emb
            
            grads = [demb, dW1, db1, dW2, db2]
            
            # Adam
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    
    # Save weights: magic, d, embed_dim, hidden, classes, vocab
    magic = 0x434F4E43  # "CONC"
    out = struct.pack("<6i", magic, CONTEXT, EMBED_DIM, HIDDEN, CLASSES, VOCAB)
    for arr in params:
        out += arr.astype("<f4").tobytes()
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
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434F4E43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], embed_dim = hd[2], hidden = hd[3], classes = hd[4], vocab = hd[5];
    if (d != 16 || embed_dim != 32 || hidden != 256 || classes != 65 || vocab != 256) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    long expected = 24 + 4L * ((long)vocab * embed_dim + (long)d * embed_dim * hidden + hidden + (long)hidden * classes + classes);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    
    const float *emb = (const float *)(hd + 6);
    const float *W1 = emb + (long)vocab * embed_dim;
    const float *b1 = W1 + (long)d * embed_dim * hidden;
    const float *W2 = b1 + hidden;
    const float *b2 = W2 + (long)hidden * classes;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    
    float *x_emb = malloc(sizeof(float) * d * embed_dim);
    float *h = malloc(sizeof(float) * hidden);
    float *logits = malloc(sizeof(float) * classes);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * embed_dim;
            memcpy(x_emb + j * embed_dim, e, sizeof(float) * embed_dim);
        }
        
        for (int u = 0; u < hidden; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * embed_dim; v++) {
                sum += x_emb[v] * W1[(long)v * hidden + u];
            }
            h[u] = sum > 0 ? sum : 0;
        }
        
        for (int c = 0; c < classes; c++) {
            float sum = b2[c];
            for (int u = 0; u < hidden; u++) {
                sum += h[u] * W2[(long)u * classes + c];
            }
            logits[c] = sum;
        }
        
        unsigned char best = 0;
        for (int c = 1; c < classes; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    
    free(x_emb); free(h); free(logits);
    if (x) free(x);
    return 0;
}
```