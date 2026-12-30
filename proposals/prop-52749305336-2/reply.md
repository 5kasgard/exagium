```hypothesis
Family: label-cnn1d. A 1D CNN with shared embedding and convolutional filters captures translation-invariant temporal patterns (spikes, level shifts, frequency changes) more effectively than position-dependent linear models. The sinusoidal data is stationary, so weight sharing across positions is appropriate. Global average pooling summarizes the sequence. If dev accuracy does not exceed label-linear by >1% or inference cost exceeds 2x, the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

E = 8
K = 8
KERNEL = 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    
    emb = (rng.normal(0, 0.1, (256, E))).astype(np.float32)
    W_conv = (rng.normal(0, math.sqrt(2.0 / (KERNEL * E)), (K, KERNEL, E))).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    W_fc = (rng.normal(0, math.sqrt(2.0 / K), (K, C))).astype(np.float32)
    b_fc = np.zeros(C, np.float32)
    
    params = [emb, W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    
    steps_per_epoch = math.ceil(n / BATCH)
    max_steps = min(MAX_EPOCHS * steps_per_epoch, math.ceil(SAMPLES / BATCH))
    t = 0
    for step in range(max_steps):
        idx = rng.choice(n, BATCH, replace=False)
        x_batch = X[idx]
        y_batch = y[idx]
        
        x_emb = emb[x_batch]
        pad = KERNEL // 2
        x_pad = np.pad(x_emb, ((0,0), (pad,pad), (0,0)), mode='constant')
        conv_out = np.zeros((BATCH, d, K), np.float32)
        for di in range(KERNEL):
            conv_out += np.einsum('bde,ke->bdk', x_pad[:, di:di+d], W_conv[:, di])
        conv_out += b_conv
        h = np.maximum(conv_out, 0)
        pool = h.mean(axis=1)
        logits = pool @ W_fc + b_fc
        
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        grad_logits = probs.copy()
        grad_logits[np.arange(BATCH), y_batch] -= 1.0
        grad_logits /= BATCH
        
        grad_W_fc = pool.T @ grad_logits
        grad_b_fc = grad_logits.sum(axis=0)
        grad_pool = grad_logits @ W_fc.T
        
        grad_h = grad_pool * (h > 0)
        
        grad_W_conv = np.zeros_like(W_conv)
        grad_b_conv = grad_h.sum(axis=(0,1))
        grad_x_pad = np.zeros_like(x_pad)
        for di in range(KERNEL):
            grad_W_conv[:, di] = np.einsum('bjk,bje->ke', grad_h, x_pad[:, di:di+d])
            grad_x_pad[:, di:di+d] += np.einsum('bjk,ke->bje', grad_h, W_conv[:, di])
        
        grad_x_emb = grad_x_pad[:, pad:pad+d]
        grad_emb = np.zeros_like(emb)
        np.add.at(grad_emb, x_batch.reshape(-1), grad_x_emb.reshape(-1, E))
        
        grad_emb += L2 * emb
        grad_W_conv += L2 * W_conv
        grad_W_fc += L2 * W_fc
        
        t += 1
        grads = [grad_emb, grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
        for i, (p, gr) in enumerate(zip(params, grads)):
            m, v = state[i]
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    
    magic = 0x434E4E31
    header = struct.pack("<6i", magic, d, E, K, KERNEL, C)
    out = header
    out += emb.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], KERNEL = hd[4], C = hd[5];
    if (C < 1 || C > 256 || KERNEL != 3) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 24 + 4L * (256L * E + K * KERNEL * E + K + K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *emb = (const float *)(hd + 6);
    const float *W_conv = emb + 256L * E;
    const float *b_conv = W_conv + K * KERNEL * E;
    const float *W_fc = b_conv + K;
    const float *b_fc = W_fc + K * C;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(d * E * sizeof(float));
    float *conv_out = malloc(d * K * sizeof(float));
    float *pool = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * E;
            float *dst = x_emb + j * E;
            for (int e_idx = 0; e_idx < E; e_idx++) dst[e_idx] = e[e_idx];
        }
        
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < K; f++) {
                float sum = b_conv[f];
                for (int di = 0; di < KERNEL; di++) {
                    int src_j = j + di - 1;
                    if (src_j >= 0 && src_j < d) {
                        const float *xsrc = x_emb + (long)src_j * E;
                        const float *w = W_conv + ((long)f * KERNEL + di) * E;
                        for (int e_idx = 0; e_idx < E; e_idx++) {
                            sum += xsrc[e_idx] * w[e_idx];
                        }
                    }
                }
                conv_out[j * K + f] = sum > 0 ? sum : 0;
            }
        }
        
        for (int f = 0; f < K; f++) {
            float sum = 0;
            for (int j = 0; j < d; j++) sum += conv_out[j * K + f];
            pool[f] = sum / d;
        }
        
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < K; f++) {
                sum += pool[f] * W_fc[(long)f * C + c];
            }
            logits[c] = sum;
        }
        
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```