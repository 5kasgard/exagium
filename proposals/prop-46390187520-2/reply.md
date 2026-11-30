```hypothesis
We propose "label-hash": a linear model on hashed n-gram features (unigrams and bigrams) with a fixed hash table size (D=16384). It captures pairwise interactions between the 16 context bytes via bigram features, which are crucial for character-level language modeling. The model has ~1M parameters (4 MB), trains in a few epochs with SGD+momentum, and inference is fast due to simple hash lookups and dense dot products. If dev accuracy does not exceed label-linear (0.3375) by at least 0.01, or if inference cost exceeds label-linear by more than 3x, the hypothesis fails.
```

```python
import json, struct, sys
import numpy as np

# Hyperparameters
D = 16384          # hash table size
CONTEXT_LEN = 16   # from card
EPOCHS = 20
BATCH = 64
LR = 0.1
MOMENTUM = 0.9
L2 = 1e-4
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def hash32(*args):
    h = 2166136261
    for x in args:
        h ^= x
        h = (h * 16777619) & 0xFFFFFFFF
    return h

def get_features(context):
    """context: bytes of length 16"""
    feats = []
    # unigrams
    for pos, b in enumerate(context):
        feats.append(hash32(pos, b) % D)
    # bigrams
    for i in range(CONTEXT_LEN):
        bi = context[i]
        for j in range(i+1, CONTEXT_LEN):
            bj = context[j]
            feats.append(hash32(i, j, bi, bj) % D)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    C = card["classes"]
    assert card["input"]["bytes"] == CONTEXT_LEN
    for t in card["input"]["types"]:
        assert t == "categorical"
    
    train_in = records(sys.argv[2])
    train_key = records(sys.argv[3])
    n = len(train_in)
    assert n == len(train_key)
    X = [bytes(rec) for rec in train_in]
    y = np.array([rec[0] for rec in train_key], dtype=np.int64)
    
    # Precompute features for all training examples
    print("Precomputing features...", file=sys.stderr)
    all_feats = [get_features(x) for x in X]
    
    rng = np.random.default_rng(SEED)
    # weights: (D, C) float32
    W = np.zeros((D, C), dtype=np.float32)
    V = np.zeros((D, C), dtype=np.float32)  # momentum buffer
    
    # Training loop
    indices = np.arange(n)
    for epoch in range(EPOCHS):
        rng.shuffle(indices)
        total_loss = 0.0
        for start in range(0, n, BATCH):
            batch_idx = indices[start:start+BATCH]
            batch_size = len(batch_idx)
            # Compute logits
            logits = np.zeros((batch_size, C), dtype=np.float32)
            for b, idx in enumerate(batch_idx):
                feats = all_feats[idx]
                logits[b] = W[feats].sum(axis=0)
            # Softmax
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Cross-entropy loss
            correct_probs = probs[np.arange(batch_size), y[batch_idx]]
            loss = -np.log(correct_probs + 1e-12).mean()
            total_loss += loss * batch_size
            # Gradient
            dlogits = probs
            dlogits[np.arange(batch_size), y[batch_idx]] -= 1.0
            dlogits /= batch_size
            # Accumulate gradient for weights
            grad = np.zeros_like(W)
            for b, idx in enumerate(batch_idx):
                feats = all_feats[idx]
                np.add.at(grad, feats, dlogits[b])
            # L2 regularization
            grad += L2 * W
            # Momentum update
            V = MOMENTUM * V - LR * grad
            W += V
        avg_loss = total_loss / n
        print(f"Epoch {epoch+1}/{EPOCHS}, loss: {avg_loss:.4f}", file=sys.stderr)
    
    # Save weights
    magic = 0x48415348  # "HASH"
    out = struct.pack("<4i", magic, D, C, CONTEXT_LEN)
    out += W.astype("<f4").tobytes()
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

static uint32_t hash32(uint32_t h, uint32_t x) {
    h ^= x;
    h *= 16777619;
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x48415348) { fprintf(stderr, "bad weights\n"); return 3; }
    int D = hd[1], C = hd[2], CONTEXT_LEN = hd[3];
    if (C != 65 || CONTEXT_LEN != 16 || D != 16384) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16 + 4L * D * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 4);
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != CONTEXT_LEN) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, CONTEXT_LEN); return 3; }
        
        for (int c = 0; c < C; c++) scores[c] = 0.0f;
        
        // Unigram features
        for (int p = 0; p < CONTEXT_LEN; p++) {
            uint32_t h = 2166136261;
            h = hash32(h, (uint32_t)p);
            h = hash32(h, (uint32_t)xi[p]);
            int idx = h % D;
            const float *w = W + (long)idx * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }
        // Bigram features
        for (int i1 = 0; i1 < CONTEXT_LEN; i1++) {
            for (int i2 = i1 + 1; i2 < CONTEXT_LEN; i2++) {
                uint32_t h = 2166136261;
                h = hash32(h, (uint32_t)i1);
                h = hash32(h, (uint32_t)i2);
                h = hash32(h, (uint32_t)xi[i1]);
                h = hash32(h, (uint32_t)xi[i2]);
                int idx = h % D;
                const float *w = W + (long)idx * C;
                for (int c = 0; c < C; c++) scores[c] += w[c];
            }
        }
        
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```