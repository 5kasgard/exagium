```hypothesis
Family: label-shared-emb (shared byte embeddings + positional embeddings + one ReLU layer).
Why: The signal is a stationary sinusoid with anomalies at unknown positions. Per-position byte tables (label-linear) use 64×256×H parameters; sharing the byte embedding across positions (256×E) and adding a small positional embedding (64×E) drastically cuts parameters while preserving position sensitivity. A single hidden layer (H=16) adds non-linearity to detect spikes/shifts. Expect higher dev accuracy than label-linear at similar or lower inference cost (fewer memory accesses).
Failure: If dev accuracy ≤ label-linear (≈0.90) or instructions/item exceed label-linear by >20%.
```
```python
import json, math, struct, sys

import numpy as np

# hyper-parameters
E = 16          # embedding size
H = 16          # hidden size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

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
    d = X.shape[1]          # 64
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # parameters
    byte_emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    pos_emb  = (rng.uniform(-1, 1, (d, E))     * math.sqrt(6.0 / d)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / E)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [byte_emb, pos_emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yy = X[idx], y[idx]
            bsz = len(yy)

            # forward
            # sum_j (byte_emb[xb[:,j]] + pos_emb[j])
            emb_sum = pos_emb.sum(axis=0, keepdims=True).astype(np.float32)  # (1, E)
            for j in range(d):
                emb_sum += byte_emb[xb[:, j]]
            h = np.maximum(emb_sum @ W1 + b1, 0)            # (bsz, H)
            logits = h @ W2 + b2                            # (bsz, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yy] -= 1.0
            grad_out = (probs / bsz).astype(np.float32)     # (bsz, C)

            # backprop
            grad_W2 = h.T @ grad_out + L2 * W2
            grad_b2 = grad_out.sum(axis=0)
            grad_h = grad_out @ W2.T
            grad_h[h == 0] = 0.0                            # ReLU derivative
            grad_W1 = emb_sum.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)

            # gradients for embeddings
            grad_emb_sum = grad_h @ W1.T                    # (bsz, E)
            grad_byte_emb = np.zeros_like(byte_emb)
            for j in range(d):
                np.add.at(grad_byte_emb, xb[:, j], grad_emb_sum)
            grad_byte_emb += L2 * byte_emb
            grad_pos_emb = np.broadcast_to(grad_emb_sum.sum(axis=0), (d, E)) + L2 * pos_emb

            grads = [grad_byte_emb, grad_pos_emb, grad_W1, grad_b1, grad_W2, grad_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x53484152  # 'SHAR'
    hdr = struct.pack("<5i", magic, d, E, H, C)
    blob = (byte_emb.tobytes() + pos_emb.tobytes() +
            W1.tobytes() + b1.tobytes() +
            W2.tobytes() + b2.tobytes())
    open(sys.argv[4], "wb").write(hdr + blob)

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x53484152) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C != 2 || d != 64 || E <= 0 || H <= 0) { fprintf(stderr, "bad header values\n"); return 3; }
    long expected = 20L + 4L * ((long)256 * E + (long)d * E + (long)E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *byte_emb = (const float *)(hd + 5);
    const float *pos_emb  = byte_emb + 256 * E;
    const float *W1       = pos_emb  + d * E;
    const float *b1       = W1       + E * H;
    const float *W2       = b1       + H;
    const float *b2       = W2       + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * E);
    float *hidden  = malloc(sizeof(float) * H);
    float *scores  = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memcpy(emb_sum, pos_emb, sizeof(float) * E);
        for (int j = 0; j < d; j++) {
            const float *be = byte_emb + xi[j] * E;
            for (int e = 0; e < E; e++) emb_sum[e] += be[e];
        }

        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int e = 0; e < E; e++) acc += emb_sum[e] * W1[e * H + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }

        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[h * C + c];
            scores[c] = acc;
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```