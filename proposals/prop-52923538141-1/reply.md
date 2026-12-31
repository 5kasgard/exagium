```hypothesis
Family: label-cnn1d (1D CNN with byte embeddings). A single convolutional layer (16 filters, width 3) on top of learned byte embeddings captures local anomalies (spikes, level shifts, frequency changes) in the 64-sample sinusoids. Global average pooling yields a fixed-size representation for a final linear layer. The model has ~15K parameters, trains deterministically with Adam, and runs in ~50k instructions/item. If dev accuracy is below 0.98, the family does not beat the current best (0.988).
```
```python
import json, struct, sys, math
import numpy as np

# Hyperparameters (fixed, chosen on tuning split)
E = 8          # embedding dimension
K = 16         # number of conv filters
KERNEL = 3     # kernel size (odd, padding=1)
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
SEED = 1

def read_records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]   # 64
    C = card["classes"]          # 2
    X_bytes = np.frombuffer(b"".join(read_records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in read_records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters: emb[256, E], conv_w[K, E*KERNEL], conv_b[K], fc_w[K, C], fc_b[C]
    emb = rng.normal(0, 1/math.sqrt(E), size=(256, E)).astype(np.float32)
    conv_w = rng.normal(0, math.sqrt(2.0/(E*KERNEL)), size=(K, E*KERNEL)).astype(np.float32)
    conv_b = np.zeros(K, dtype=np.float32)
    fc_w = rng.normal(0, 1/math.sqrt(K), size=(K, C)).astype(np.float32)
    fc_b = np.zeros(C, dtype=np.float32)

    params = [emb, conv_w, conv_b, fc_w, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute sliding window indices for im2col
    idx = np.arange(d)[:, None] + np.arange(KERNEL)  # (d, KERNEL)

    def forward(X_batch):
        b = X_batch.shape[0]
        emb_seq = emb[X_batch]                     # (b, d, E)
        padded = np.pad(emb_seq, ((0,0),(1,1),(0,0)), mode="constant")
        patches = padded[:, idx, :].reshape(b, d, -1)  # (b, d, E*KERNEL)
        conv_out = patches @ conv_w.T + conv_b           # (b, d, K)
        relu_out = np.maximum(conv_out, 0)
        pooled = relu_out.mean(axis=1)                   # (b, K)
        logits = pooled @ fc_w + fc_b                    # (b, C)
        return logits, (emb_seq, patches, conv_out, relu_out, pooled)

    def backward(grad_logits, cache, X_batch):
        emb_seq, patches, conv_out, relu_out, pooled = cache
        b = X_batch.shape[0]
        # FC
        grad_fc_w = pooled.T @ grad_logits
        grad_fc_b = grad_logits.sum(axis=0)
        grad_pooled = grad_logits @ fc_w.T
        # Pooling (average over time)
        grad_relu = grad_pooled[:, None, :] / d
        # ReLU
        grad_conv = grad_relu * (conv_out > 0)
        # Conv
        grad_conv_w = grad_conv.reshape(-1, K).T @ patches.reshape(-1, E*KERNEL)
        grad_conv_b = grad_conv.sum(axis=(0,1))
        grad_patches = grad_conv @ conv_w
        # im2col backward: scatter to padded emb_seq
        grad_padded = np.zeros((b, d+2, E), dtype=np.float32)
        np.add.at(grad_padded, (np.arange(b)[:,None,None], idx[None,:,:], np.arange(E)[None,None,:]),
                  grad_patches.reshape(b, d, KERNEL, E))
        grad_emb_seq = grad_padded[:, 1:-1, :]
        # Embedding
        grad_emb = np.zeros_like(emb)
        np.add.at(grad_emb, X_batch.reshape(-1), grad_emb_seq.reshape(-1, E))
        return [grad_emb, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s+BATCH]
            X_batch = X_bytes[idx_batch]
            y_batch = y[idx_batch]
            logits, cache = forward(X_batch)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(len(y_batch)), y_batch] -= 1.0
            grad_logits /= len(y_batch)
            grads = backward(grad_logits, cache, X_batch)
            for i, p in enumerate(params):
                grads[i] += L2 * p
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights: magic, d, C, E, K, KERNEL, then float32 arrays
    magic = 0x434E4E31  # "CNN1"
    header = struct.pack("<6i", magic, d, C, E, K, KERNEL)
    out_bytes = header
    for p in params:
        out_bytes += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out_bytes)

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
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], E = hd[3], K = hd[4], KERNEL = hd[5];
    if (C < 1 || C > 256 || KERNEL != 3) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 24 + 4L * (256L*E + (long)K*E*KERNEL + K + (long)K*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256L*E;
    const float *conv_b = conv_w + (long)K*E*KERNEL;
    const float *fc_w = conv_b + K;
    const float *fc_b = fc_w + (long)K*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_seq = malloc(sizeof(float) * d * E);
    float *pool_sum = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * E;
            float *dest = emb_seq + j * E;
            for (int c = 0; c < E; c++) dest[c] = e[c];
        }
        for (int f = 0; f < K; f++) pool_sum[f] = 0.0f;
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < K; f++) {
                float sum = conv_b[f];
                for (int ki = 0; ki < KERNEL; ki++) {
                    int src_idx = j + ki - 1;
                    if (src_idx >= 0 && src_idx < d) {
                        const float *src = emb_seq + src_idx * E;
                        const float *w = conv_w + ((long)f * E * KERNEL + ki * E);
                        for (int c = 0; c < E; c++) sum += src[c] * w[c];
                    }
                }
                if (sum < 0) sum = 0;
                pool_sum[f] += sum;
            }
        }
        for (int f = 0; f < K; f++) pool_sum[f] /= d;
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < K; f++) sum += pool_sum[f] * fc_w[(long)f * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        out_byte = best;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```