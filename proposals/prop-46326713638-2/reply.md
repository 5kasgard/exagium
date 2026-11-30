```hypothesis
Family: ngram-hash-linear (n-gram hashing + linear scoring)
Why: Character-level language modeling benefits from local sequential patterns (n-grams). Position-independent one-hots (label-linear) miss "th"->'e' patterns. Hashing n-grams (lengths 1-4) into a fixed table captures these efficiently with ~17MB weights. SGD with per-bucket AdaGrad learns fast.
Failure: If dev accuracy <= 0.34 (label-linear) or inference > 3x label-linear cycles.
```

```python
import json, math, struct, sys
import numpy as np

HASH_BITS = 16
MAX_NGRAM = 4
SEED = 1
LR = 0.1
L2 = 1e-5
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 20

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in y_recs], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    
    num_buckets = 1 << HASH_BITS
    mask = num_buckets - 1
    table = np.zeros((num_buckets, C), dtype=np.float32)
    ada = np.zeros(num_buckets, dtype=np.float32)
    
    print("Precomputing n-gram hashes...", file=sys.stderr)
    all_hashes = np.zeros((n, d * MAX_NGRAM), dtype=np.int32)
    hash_counts = np.zeros(n, dtype=np.int32)
    for i in range(n):
        ctx = X[i]
        h_list = []
        for ngram_len in range(1, MAX_NGRAM + 1):
            for start in range(d - ngram_len + 1):
                h = 2166136261
                for k in range(ngram_len):
                    h ^= ctx[start + k]
                    h = (h * 16777619) & 0xFFFFFFFF
                h_list.append(h & mask)
        cnt = len(h_list)
        all_hashes[i, :cnt] = h_list
        hash_counts[i] = cnt
    ngrams_per_ex = hash_counts[0]
    print(f"Done. {ngrams_per_ex} n-grams per context", file=sys.stderr)
    
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    max_batch_hashes = BATCH * ngrams_per_ex
    batch_hashes = np.zeros(max_batch_hashes, dtype=np.int32)
    batch_ex_idx = np.zeros(max_batch_hashes, dtype=np.int32)
    
    for epoch in range(epochs):
        order = rng.permutation(n)
        total_loss = 0.0
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            batch_size = len(idx)
            ptr = 0
            for b, i in enumerate(idx):
                cnt = hash_counts[i]
                batch_hashes[ptr:ptr+cnt] = all_hashes[i, :cnt]
                batch_ex_idx[ptr:ptr+cnt] = b
                ptr += cnt
            num_hashes = ptr
            bh = batch_hashes[:num_hashes]
            bei = batch_ex_idx[:num_hashes]
            
            scores = np.zeros((batch_size, C), dtype=np.float32)
            np.add.at(scores, bei, table[bh])
            
            max_scores = scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores - max_scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            correct_probs = probs[np.arange(batch_size), y[idx]]
            loss = -np.log(correct_probs + 1e-12).mean()
            total_loss += loss * batch_size
            
            grad = probs
            grad[np.arange(batch_size), y[idx]] -= 1.0
            grad /= batch_size
            
            unique_buckets, inverse = np.unique(bh, return_inverse=True)
            grad_batch = grad[bei]
            bucket_grad_sum = np.zeros((len(unique_buckets), C), dtype=np.float32)
            np.add.at(bucket_grad_sum, inverse, grad_batch)
            
            g = bucket_grad_sum + L2 * table[unique_buckets]
            ada_vals = ada[unique_buckets]
            ada_vals += np.sum(g * g, axis=1)
            lr = LR / (np.sqrt(ada_vals) + 1e-8)
            table[unique_buckets] -= lr[:, np.newaxis] * g
            ada[unique_buckets] = ada_vals
        avg_loss = total_loss / n
        print(f"Epoch {epoch+1}/{epochs}, loss={avg_loss:.4f}", file=sys.stderr)
    
    magic = 0x4E474C31
    out = struct.pack("<5i", magic, d, C, HASH_BITS, MAX_NGRAM)
    out += table.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, (k >> 8) & 255, (k >> 16) & 255, (k >> 24) & 255};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

static uint32_t fnv1a(const unsigned char *data, int len) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= 16777619u;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x4E474C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], hash_bits = hd[3], max_ngram = hd[4];
    int num_buckets = 1 << hash_bits;
    int mask = num_buckets - 1;
    long expected = 20L + (long)num_buckets * C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *table = (const float *)(hd + 5);
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = 0.0f;
        for (int ngram_len = 1; ngram_len <= max_ngram; ngram_len++) {
            for (int start = 0; start <= d - ngram_len; start++) {
                uint32_t h = fnv1a(xi + start, ngram_len);
                int bucket = h & mask;
                const float *w = table + (long)bucket * C;
                for (int c = 0; c < C; c++) acc[c] += w[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```