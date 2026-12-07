```hypothesis
Family: label-hashed-ngram (hashed character n-gram embeddings with one ReLU layer).
Why: Fixed-context character prediction benefits from explicit n-gram features (1..4-grams) which capture local syntax better than position-wise tables. Feature hashing compresses the large n-gram space into fixed learnable embeddings, sharing statistical strength across similar n-grams. A hidden layer enables learned interpolation of n-gram orders. This should exceed Kneser-Ney's 0.5157 by adapting smoothing to context and modeling 4-gram dependencies.
Failure indicator: dev accuracy < 0.48 or inference > 50k instructions/item.
```
```python
import json, math, struct, sys
import numpy as np

NGRAM_MAX = 4
BUCKETS = 2048
D = 32
H = 128
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def fnv1a_hash(arr):
    h = 2166136261
    for b in arr:
        h ^= int(b)
        h = (h * 16777619) & 0xFFFFFFFF
    return h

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
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(-1, 16)
    y = np.array([r[0] for r in y_recs], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    
    rng = np.random.default_rng(SEED)
    
    embed = [rng.normal(0, 0.01, (BUCKETS, D)).astype(np.float32) for _ in range(NGRAM_MAX)]
    W1 = rng.normal(0, math.sqrt(2.0/(NGRAM_MAX*D)), (NGRAM_MAX*D, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0/H), (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    
    params = embed + [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    
    print("Precomputing n-gram hashes...", file=sys.stderr)
    all_buckets = []
    for n_order in range(1, NGRAM_MAX+1):
        num_ngrams = 16 - n_order + 1
        buckets_n = np.zeros((n, num_ngrams), dtype=np.int32)
        for i in range(n):
            for j in range(num_ngrams):
                buckets_n[i, j] = fnv1a_hash(X[i, j:j+n_order]) % BUCKETS
        all_buckets.append(buckets_n)
    
    def forward(idx_batch):
        batch_size = len(idx_batch)
        vec = np.zeros((batch_size, NGRAM_MAX * D), dtype=np.float32)
        for ni in range(NGRAM_MAX):
            b_idx = all_buckets[ni][idx_batch]
            vec[:, ni*D:(ni+1)*D] = np.sum(embed[ni][b_idx], axis=1)
        hidden = vec @ W1 + b1
        np.maximum(hidden, 0, out=hidden)
        logits = hidden @ W2 + b2
        return vec, hidden, logits
    
    def loss_grad(logits, labels):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(labels)), labels] + 1e-12).mean()
        grad = probs
        grad[np.arange(len(labels)), labels] -= 1.0
        grad /= len(labels)
        return loss, grad.astype(np.float32)
    
    t = 0
    num_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(num_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            vec, hidden, logits = forward(idx)
            loss, dlogits = loss_grad(logits, y[idx])
            
            dW2 = hidden.T @ dlogits
            db2 = dlogits.sum(axis=0)
            dhidden = dlogits @ W2.T
            dhidden[hidden <= 0] = 0
            dW1 = vec.T @ dhidden
            db1 = dhidden.sum(axis=0)
            dvec = dhidden @ W1.T
            
            dembed = [np.zeros_like(e) for e in embed]
            for ni in range(NGRAM_MAX):
                D_start = ni * D
                dvec_ni = dvec[:, D_start:D_start+D]
                b_idx = all_buckets[ni][idx]
                np.add.at(dembed[ni], b_idx.ravel(), np.repeat(dvec_ni, b_idx.shape[1], axis=0))
            
            grads = dembed + [dW1, db1, dW2, db2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                gr += L2 * p
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        print(f"Epoch {epoch+1}/{num_epochs}, loss={loss:.4f}", file=sys.stderr)
    
    magic = 0x484E474D
    out = struct.pack("<6i", magic, NGRAM_MAX, BUCKETS, D, H, C)
    for e in embed:
        out += e.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static uint32_t fnv1a_hash(const unsigned char *data, int len) {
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 24 || hd[0] != 0x484E474D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int NGRAM_MAX = hd[1], BUCKETS = hd[2], D = hd[3], H = hd[4], C = hd[5];
    if (NGRAM_MAX != 4 || BUCKETS != 2048 || D != 32 || H != 128 || C != 65) {
        fprintf(stderr, "unexpected hyperparameters\n"); return 3;
    }
    long expected = 24 + 4L*BUCKETS*D*4 + 4L*(4*D)*H + 4L*H + 4L*H*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    
    float *ptr = (float *)(hd + 6);
    float *embed[4];
    for (int i = 0; i < 4; i++) { embed[i] = ptr; ptr += BUCKETS * D; }
    float *W1 = ptr; ptr += (4*D) * H;
    float *b1 = ptr; ptr += H;
    float *W2 = ptr; ptr += H * C;
    float *b2 = ptr;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *vec = malloc(sizeof(float) * 4 * D);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        
        memset(vec, 0, sizeof(float) * 4 * D);
        for (int n_order = 1; n_order <= 4; n_order++) {
            int num_ngrams = 16 - n_order + 1;
            float *vec_n = vec + (n_order-1)*D;
            for (int start = 0; start < num_ngrams; start++) {
                uint32_t h = fnv1a_hash(xi + start, n_order);
                int bucket = h % BUCKETS;
                const float *emb = embed[n_order-1] + bucket * D;
                for (int d = 0; d < D; d++) vec_n[d] += emb[d];
            }
        }
        
        for (int j = 0; j < H; j++) {
            float sum = b1[j];
            for (int k = 0; k < 4*D; k++) sum += vec[k] * W1[k * H + j];
            hidden[j] = sum > 0 ? sum : 0;
        }
        
        for (int j = 0; j < C; j++) {
            float sum = b2[j];
            for (int k = 0; k < H; k++) sum += hidden[k] * W2[k * C + j];
            logits[j] = sum;
        }
        
        unsigned char best = 0;
        for (int j = 1; j < C; j++) if (logits[j] > logits[best]) best = j;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```