```hypothesis
The label-conv family uses a tiny 1D convolutional network with shared byte embeddings and weight sharing across the 16-byte context. Local character n-gram patterns (e.g., "the", "ing") are captured by the convolutional filters, while global max-pooling provides position invariance. This should outperform Kneser-Ney (0.5157) by learning distributed representations, at lower CPU cost than label-gbdt due to extreme parameter sharing (~8k params). Failure: dev accuracy ≤ 0.5157 or Ir/item > 5000.
```

```python
import json, math, struct, sys
import numpy as np

EMB_DIM = 16
NUM_FILTERS = 32
KERNEL_SIZE = 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]          # 16
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.uniform(-1, 1, (256, EMB_DIM)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (NUM_FILTERS, EMB_DIM, KERNEL_SIZE)) * math.sqrt(6.0 / (EMB_DIM * KERNEL_SIZE))).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    fc_w = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * math.sqrt(6.0 / NUM_FILTERS)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [emb, conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Adam
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # forward
            # embed: (B, 16, EMB_DIM)
            e = emb[xb]
            # conv: valid, stride 1 -> (B, 14, NUM_FILTERS)
            conv_out = np.zeros((B, d - KERNEL_SIZE + 1, NUM_FILTERS), np.float32)
            for f in range(NUM_FILTERS):
                for p in range(d - KERNEL_SIZE + 1):
                    window = e[:, p:p+KERNEL_SIZE, :]           # (B, 3, EMB_DIM)
                    conv_out[:, p, f] = (window * conv_w[f].T).sum(axis=(1,2)) + conv_b[f]
            # ReLU
            np.maximum(conv_out, 0, out=conv_out)
            # global max pool over positions -> (B, NUM_FILTERS)
            pooled = conv_out.max(axis=1)
            # fc
            logits = pooled @ fc_w + fc_b               # (B, C)
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B

            # backward
            # fc gradients
            grad_fc_w = pooled.T @ probs + L2 * fc_w
            grad_fc_b = probs.sum(axis=0)
            grad_pooled = probs @ fc_w.T

            # max-pool backward: only max positions get gradient
            grad_conv = np.zeros_like(conv_out)
            max_pos = conv_out.argmax(axis=1)          # (B, NUM_FILTERS)
            for b in range(B):
                for f in range(NUM_FILTERS):
                    grad_conv[b, max_pos[b, f], f] = grad_pooled[b, f]

            # ReLU backward
            grad_conv[conv_out == 0] = 0

            # conv backward
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            grad_emb = np.zeros_like(emb)
            for f in range(NUM_FILTERS):
                grad_conv_b[f] = grad_conv[:, :, f].sum()
                for p in range(d - KERNEL_SIZE + 1):
                    g = grad_conv[:, p, f][:, None, None]          # (B,1,1)
                    window = e[:, p:p+KERNEL_SIZE, :]              # (B,3,EMB_DIM)
                    grad_conv_w[f] += (g * window).sum(axis=0).T   # (EMB_DIM,3) -> transpose to (3,EMB_DIM)? wait shape
            # fix shape: conv_w[f] is (EMB_DIM, KERNEL_SIZE)
            # window is (B, KERNEL_SIZE, EMB_DIM)
            # g is (B,1,1)
            # (g * window) -> (B, KERNEL_SIZE, EMB_DIM) sum over B -> (KERNEL_SIZE, EMB_DIM) -> transpose -> (EMB_DIM, KERNEL_SIZE)
                    grad_emb[xb[:, p:p+KERNEL_SIZE]] += (g * conv_w[f].T).sum(axis=0)   # (B, KERNEL_SIZE, EMB_DIM) ? Need to accumulate per byte
            # The above is tricky; we'll do a simpler but slower accumulation for correctness
            grad_emb = np.zeros_like(emb)
            for f in range(NUM_FILTERS):
                for p in range(d - KERNEL_SIZE + 1):
                    g = grad_conv[:, p, f]                 # (B,)
                    # gradient wrt embeddings at positions p:p+KERNEL_SIZE
                    # conv_w[f] shape (EMB_DIM, KERNEL_SIZE)
                    # for each batch, add g[b] * conv_w[f][:, k] to emb[ xb[b, p+k] ]
                    for k in range(KERNEL_SIZE):
                        bytes_at_k = xb[:, p+k]            # (B,)
                        # vectorized: for each byte value, accumulate g where bytes_at_k == v
                        # We'll use np.add.at
                        np.add.at(grad_emb, bytes_at_k, g[:, None] * conv_w[f][:, k][None, :])
            grad_conv_w += L2 * conv_w

            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export weights
    magic = 0x434E4E   # 'CNN'
    out = struct.pack("<5i", magic, EMB_DIM, NUM_FILTERS, KERNEL_SIZE, C)
    out += emb.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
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
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E) { fprintf(stderr, "bad weights\n"); return 3; }
    int EMB_DIM = hd[1], NUM_FILTERS = hd[2], KERNEL_SIZE = hd[3], C = hd[4];
    int d = 16;  // fixed by task
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * EMB_DIM;
    const float *conv_w = p; p += NUM_FILTERS * EMB_DIM * KERNEL_SIZE;
    const float *conv_b = p; p += NUM_FILTERS;
    const float *fc_w = p; p += NUM_FILTERS * C;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *e = malloc(sizeof(float) * d * EMB_DIM);
    float *conv_out = malloc(sizeof(float) * (d - KERNEL_SIZE + 1) * NUM_FILTERS);
    float *pooled = malloc(sizeof(float) * NUM_FILTERS);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embed
        for (int j = 0; j < d; j++) {
            const float *src = emb + xi[j] * EMB_DIM;
            float *dst = e + j * EMB_DIM;
            memcpy(dst, src, EMB_DIM * sizeof(float));
        }

        // conv + ReLU
        int P = d - KERNEL_SIZE + 1;
        for (int f = 0; f < NUM_FILTERS; f++) {
            float bias = conv_b[f];
            const float *wf = conv_w + f * EMB_DIM * KERNEL_SIZE;
            for (int p = 0; p < P; p++) {
                float sum = bias;
                for (int k = 0; k < KERNEL_SIZE; k++) {
                    const float *win = e + (p + k) * EMB_DIM;
                    const float *wk = wf + k * EMB_DIM;
                    for (int c = 0; c < EMB_DIM; c++) sum += win[c] * wk[c];
                }
                conv_out[p * NUM_FILTERS + f] = sum > 0 ? sum : 0;
            }
        }

        // global max pool
        for (int f = 0; f < NUM_FILTERS; f++) {
            float m = conv_out[f];
            for (int p = 1; p < P; p++) {
                float v = conv_out[p * NUM_FILTERS + f];
                if (v > m) m = v;
            }
            pooled[f] = m;
        }

        // fc
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < NUM_FILTERS; f++) sum += pooled[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```