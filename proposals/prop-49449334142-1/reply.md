```hypothesis
Character-level GRU with 64-dim embeddings and 128 hidden units processes the 16-byte context sequentially, capturing positional and sequential dependencies that n-grams and position-independent MLPs miss. The recurrent structure should model variable-length patterns in text better than fixed-context n-grams, potentially exceeding Kneser-Ney's 0.5157 dev accuracy. Failure mode: if 16 bytes is insufficient context for recurrent state to outperform carefully smoothed n-grams, or if optimization gets stuck in poor local minima.
```
```python
import json, math, struct, sys
import numpy as np

EMB_DIM = 64
HIDDEN = 128
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
CLIP_NORM = 1.0

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    V = 256
    d = card["input"]["bytes"]
    
    rng = np.random.default_rng(SEED)
    
    W_emb = (rng.normal(0, 0.02, (V, EMB_DIM))).astype(np.float32)
    W_gru = (rng.normal(0, 0.02, (EMB_DIM, 3*HIDDEN)) * np.sqrt(2.0/EMB_DIM)).astype(np.float32)
    U_gru = (rng.normal(0, 0.02, (HIDDEN, 3*HIDDEN)) * np.sqrt(2.0/HIDDEN)).astype(np.float32)
    b_gru = np.zeros(3*HIDDEN, dtype=np.float32)
    W_out = (rng.normal(0, 0.02, (HIDDEN, C)) * np.sqrt(2.0/HIDDEN)).astype(np.float32)
    b_out = np.zeros(C, dtype=np.float32)
    
    params = [W_emb, W_gru, U_gru, b_gru, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    
    n = X.shape[0]
    t = 0
    
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            B = x_batch.shape[0]
            
            h_hist = np.zeros((B, d+1, HIDDEN), dtype=np.float32)
            z_hist = np.zeros((B, d, HIDDEN), dtype=np.float32)
            r_hist = np.zeros((B, d, HIDDEN), dtype=np.float32)
            h_tilde_hist = np.zeros((B, d, HIDDEN), dtype=np.float32)
            x_emb_hist = np.zeros((B, d, EMB_DIM), dtype=np.float32)
            
            h = np.zeros((B, HIDDEN), dtype=np.float32)
            for step in range(d):
                x_t = x_batch[:, step]
                x_emb = W_emb[x_t]
                x_emb_hist[:, step] = x_emb
                
                gate = x_emb @ W_gru + h @ U_gru + b_gru
                z = sigmoid(gate[:, :HIDDEN])
                r = sigmoid(gate[:, HIDDEN:2*HIDDEN])
                h_tilde = np.tanh(gate[:, 2*HIDDEN:])
                
                z_hist[:, step] = z
                r_hist[:, step] = r
                h_tilde_hist[:, step] = h_tilde
                
                h = (1 - z) * h + z * h_tilde
                h_hist[:, step+1] = h
            
            logits = h @ W_out + b_out
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            
            grad_logits = probs
            grad_logits[np.arange(B), y_batch] -= 1.0
            grad_logits /= B
            
            grad_W_out = h_hist[:, -1].T @ grad_logits
            grad_b_out = grad_logits.sum(axis=0)
            grad_h = grad_logits @ W_out.T
            
            grad_W_emb = np.zeros_like(W_emb)
            grad_W_gru = np.zeros_like(W_gru)
            grad_U_gru = np.zeros_like(U_gru)
            grad_b_gru = np.zeros_like(b_gru)
            
            W_z, W_r, W_h = W_gru[:, :HIDDEN], W_gru[:, HIDDEN:2*HIDDEN], W_gru[:, 2*HIDDEN:]
            U_z, U_r, U_h = U_gru[:, :HIDDEN], U_gru[:, HIDDEN:2*HIDDEN], U_gru[:, 2*HIDDEN:]
            
            for step in reversed(range(d)):
                h_prev = h_hist[:, step]
                z = z_hist[:, step]
                r = r_hist[:, step]
                h_tilde = h_tilde_hist[:, step]
                x_emb = x_emb_hist[:, step]
                x_t = x_batch[:, step]
                
                grad_z = (h_tilde - h_prev) * grad_h
                grad_h_tilde = z * grad_h
                grad_h_prev = (1 - z) * grad_h
                
                dgate_z = grad_z * z * (1 - z)
                dgate_h = grad_h_tilde * (1 - h_tilde * h_tilde)
                
                grad_r = (dgate_h @ U_h.T) * h_prev
                dgate_r = grad_r * r * (1 - r)
                
                grad_h_prev += dgate_z @ U_z.T
                grad_h_prev += dgate_r @ U_r.T
                grad_h_prev += (dgate_h @ U_h.T) * r
                
                grad_W_gru[:, :HIDDEN] += x_emb.T @ dgate_z
                grad_W_gru[:, HIDDEN:2*HIDDEN] += x_emb.T @ dgate_r
                grad_W_gru[:, 2*HIDDEN:] += x_emb.T @ dgate_h
                
                grad_U_gru[:, :HIDDEN] += h_prev.T @ dgate_z
                grad_U_gru[:, HIDDEN:2*HIDDEN] += h_prev.T @ dgate_r
                grad_U_gru[:, 2*HIDDEN:] += (r * h_prev).T @ dgate_h
                
                grad_b_gru[:HIDDEN] += dgate_z.sum(axis=0)
                grad_b_gru[HIDDEN:2*HIDDEN] += dgate_r.sum(axis=0)
                grad_b_gru[2*HIDDEN:] += dgate_h.sum(axis=0)
                
                grad_x_emb = dgate_z @ W_z.T + dgate_r @ W_r.T + dgate_h @ W_h.T
                np.add.at(grad_W_emb, x_t, grad_x_emb)
                
                grad_h = grad_h_prev
            
            grad_W_out += L2 * W_out
            grad_b_out += L2 * b_out
            grad_W_gru += L2 * W_gru
            grad_U_gru += L2 * U_gru
            grad_b_gru += L2 * b_gru
            grad_W_emb += L2 * W_emb
            
            grads = [grad_W_emb, grad_W_gru, grad_U_gru, grad_b_gru, grad_W_out, grad_b_out]
            total_norm = np.sqrt(sum(np.sum(g*g) for g in grads))
            if total_norm > CLIP_NORM:
                scale = CLIP_NORM / total_norm
                grads = [g * scale for g in grads]
            
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    
    magic = 0x47525531
    out = struct.pack("<5i", magic, d, EMB_DIM, HIDDEN, C)
    out += W_emb.astype("<f4").tobytes()
    out += W_gru.astype("<f4").tobytes()
    out += U_gru.astype("<f4").tobytes()
    out += b_gru.astype("<f4").tobytes()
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

static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanhf(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], EMB_DIM = hd[2], HIDDEN = hd[3], C = hd[4];
    long expected = 20L + 4L * ((long)256 * EMB_DIM + (long)EMB_DIM * 3 * HIDDEN + (long)HIDDEN * 3 * HIDDEN + 3 * HIDDEN + (long)HIDDEN * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    
    const float *W_emb = (const float *)(hd + 5);
    const float *W_gru = W_emb + 256 * EMB_DIM;
    const float *U_gru = W_gru + (long)EMB_DIM * 3 * HIDDEN;
    const float *b_gru = U_gru + (long)HIDDEN * 3 * HIDDEN;
    const float *W_out = b_gru + 3 * HIDDEN;
    const float *b_out = W_out + (long)HIDDEN * C;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(HIDDEN, sizeof(float));
    float *gate = malloc(3 * HIDDEN * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, HIDDEN * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *x_emb = W_emb + xi[step] * EMB_DIM;
            for (int j = 0; j < 3 * HIDDEN; j++) {
                float sum = b_gru[j];
                for (int k2 = 0; k2 < EMB_DIM; k2++) sum += x_emb[k2] * W_gru[k2 * 3 * HIDDEN + j];
                for (int k2 = 0; k2 < HIDDEN; k2++) sum += h[k2] * U_gru[k2 * 3 * HIDDEN + j];
                gate[j] = sum;
            }
            for (int j = 0; j < HIDDEN; j++) {
                float z = sigmoidf(gate[j]);
                float r = sigmoidf(gate[HIDDEN + j]);
                float h_tilde = tanhf(gate[2 * HIDDEN + j]);
                h[j] = (1.0f - z) * h[j] + z * h_tilde;
            }
        }
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < HIDDEN; j++) sum += h[j] * W_out[j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```