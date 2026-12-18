```hypothesis
Family: label-tdiff (Temporal Difference MLP). Anomalies in sinusoids (spikes, level shifts, frequency changes) produce sharp signatures in first/second differences. A 2-layer MLP (189→32→2) on [raw, ∇, ∇²] features captures these non-linear temporal patterns better than raw-only linear models, with only ~6k FLOPs/item. Failure: if anomalies are purely amplitude-based without temporal structure, raw linear may suffice.
```
```python
import json, math, struct, sys
import numpy as np

H = 32
SEED, LR, L2, BATCH, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X_bytes.shape
    assert d == 64
    
    X = X_bytes.astype(np.float32)
    diff1 = X[:, 1:] - X[:, :-1]
    diff2 = diff1[:, 1:] - diff1[:, :-1]
    features = np.concatenate([X, diff1, diff2], axis=1)
    d_in = features.shape[1]
    
    means = features.mean(axis=0).astype(np.float32)
    stds = features.std(axis=0).astype(np.float32)
    stds[stds == 0] = 1.0
    Z = ((features - means) / stds).astype(np.float32)
    
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (d_in, H)) * math.sqrt(6.0 / d_in)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    
    t = 0
    for _ in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a1 = z @ W1 + b1
            h = np.maximum(a1, 0)
            logits = h @ W2 + b2
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g2 = (probs / len(yy)).astype(np.float32)
            gW2 = h.T @ g2 + L2 * W2
            gb2 = g2.sum(axis=0)
            gh = g2 @ W2.T
            gh[a1 <= 0] = 0
            gW1 = z.T @ gh + L2 * W1
            gb1 = gh.sum(axis=0)
            grads = [gW1, gb1, gW2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    
    out = struct.pack("<4i", 0x54444631, d_in, H, C)
    out += means.astype("<f4").tobytes()
    out += stds.astype("<f4").tobytes()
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x54444631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d_in = hd[1], H = hd[2], C = hd[3];
    if (C != 2 || d_in != 189 || H != 32) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (d_in * 2 + d_in * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    
    const float *means = (const float *)(hd + 4);
    const float *stds = means + d_in;
    const float *W1 = stds + d_in;
    const float *b1 = W1 + (long)d_in * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * d_in);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        
        for (int j = 0; j < 64; j++) feat[j] = (float)xi[j];
        for (int j = 0; j < 63; j++) feat[64 + j] = (float)xi[j+1] - (float)xi[j];
        for (int j = 0; j < 62; j++) {
            float d1 = (float)xi[j+1] - (float)xi[j];
            float d2 = (float)xi[j+2] - (float)xi[j+1];
            feat[127 + j] = d2 - d1;
        }
        
        for (int j = 0; j < d_in; j++) feat[j] = (feat[j] - means[j]) / stds[j];
        
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < d_in; j++) sum += feat[j] * W1[(long)j * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    
    free(feat); free(hidden); free(logits);
    return 0;
}
```