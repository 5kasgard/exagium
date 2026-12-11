```hypothesis
Family: label-hashngram (hashed n-gram logistic regression). It extracts all 70 contiguous n-grams (lengths 1–5) from the 16-byte context, hashes them to a 16384-slot table with FNV-1a, and trains a discriminative linear model with Adam. This captures variable-order context like Kneser-Ney but learns weights directly for accuracy, generalizes via hash collisions, and uses the full context window. If dev accuracy ≤ 0.5157, discriminative n-gram hashing alone is insufficient for this task.
```
```python
import json, math, struct, sys
import numpy as np

TABLE_SIZE = 16384
MAX_NGRAM = 5
CONTEXT_LEN = 16
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
MAGIC = 0x484E474D  # 'HNGM'

def fnv1a_64(data):
    h = 0xcbf29ce484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def get_ngram_hashes(context):
    hashes = []
    for start in range(CONTEXT_LEN):
        for length in range(1, MAX_NGRAM+1):
            if start + length <= CONTEXT_LEN:
                ngram = context[start:start+length]
                h = fnv1a_64(ngram) & (TABLE_SIZE - 1)
                hashes.append(h)
    return np.array(hashes, dtype=np.int32)

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == CONTEXT_LEN
    assert card["classes"] == 65
    C = card["classes"]
    
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    N = len(X_recs)
    assert len(y_recs) == N
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(N, CONTEXT_LEN)
    y = np.array([r[0] for r in y_recs], dtype=np.int64)
    
    print("Precomputing n-gram hashes...")
    all_hashes = np.zeros((N, 70), dtype=np.int32)
    for i in range(N):
        all_hashes[i] = get_ngram_hashes(X[i].tobytes())
    
    rng = np.random.default_rng(SEED)
    W = rng.normal(0, 0.01, size=(TABLE_SIZE, C)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    
    mW = np.zeros_like(W)
    vW = np.zeros_like(W)
    mb = np.zeros_like(b)
    vb = np.zeros_like(b)
    t = 0
    
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / N))
    print(f"Training for {max_epochs} epochs...")
    
    for epoch in range(max_epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            W_grad = np.zeros_like(W)
            b_grad = np.zeros_like(b)
            
            for i in idx:
                feat = all_hashes[i]
                logits = W[feat].sum(axis=0) + b
                logits -= logits.max()
                exp = np.exp(logits)
                probs = exp / exp.sum()
                probs[y[i]] -= 1.0
                W_grad[feat] += probs
                b_grad += probs
            
            W_grad += L2 * W
            
            t += 1
            lr_t = LR * math.sqrt(1 - 0.999**t) / (1 - 0.9**t)
            mW *= 0.9; mW += 0.1 * W_grad
            vW *= 0.999; vW += 0.001 * W_grad * W_grad
            W -= lr_t * mW / (np.sqrt(vW) + 1e-8)
            mb *= 0.9; mb += 0.1 * b_grad
            vb *= 0.999; vb += 0.001 * b_grad * b_grad
            b -= lr_t * mb / (np.sqrt(vb) + 1e-8)
        
        if (epoch+1) % 10 == 0:
            print(f"  Epoch {epoch+1}/{max_epochs}")
    
    out = struct.pack("<4i", MAGIC, TABLE_SIZE, C, MAX_NGRAM)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)
    print(f"Saved weights to {sys.argv[4]}")

if __name__ == "__main__":
    main()
```
```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TABLE_SIZE 16384
#define MAX_NGRAM 5
#define CONTEXT_LEN 16
#define MAGIC 0x484E474D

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

static uint64_t fnv1a_64(const unsigned char *data, int len) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int table_size = hd[1], C = hd[2], max_ngram = hd[3];
    if (table_size != TABLE_SIZE || C != 65 || max_ngram != MAX_NGRAM) {
        fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 16 + 4L * table_size * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    
    const float *W = (const float *)(hd + 4);
    const float *b = (const float *)(W + (long)table_size * C);
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *logits = malloc(sizeof(float) * C);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != CONTEXT_LEN) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, CONTEXT_LEN); return 3; }
        
        for (int c = 0; c < C; c++) logits[c] = b[c];
        
        for (int start = 0; start < CONTEXT_LEN; start++) {
            for (int len = 1; len <= MAX_NGRAM; len++) {
                if (start + len > CONTEXT_LEN) break;
                uint64_t h = fnv1a_64(xi + start, len);
                int idx = (int)(h & (TABLE_SIZE - 1));
                const float *wrow = W + (long)idx * C;
                for (int c = 0; c < C; c++) logits[c] += wrow[c];
            }
        }
        
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```