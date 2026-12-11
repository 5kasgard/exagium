```hypothesis
Family: label-gru — a tiny GRU with byte embeddings. Character-level language modeling benefits from sequential state; n-gram models (label-kn) only capture fixed-order statistics. A GRU with 32-d embeddings and 64 hidden units (~25k params) can learn longer-range dependencies while staying in L1 cache for fast inference. If dev accuracy ≤ 0.5157 (label-kn) the hypothesis fails.
```

```python
"""label-gru: GRU with embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format: magic 0x47525531, version, E, H, C; uint8 map[256]; float32 embed[C,E], W_z,W_r,W_h[(E+H),H], b_z,b_r,b_h[H], W_out[H,C], b_out[C]."""
import json, math, struct, sys
import numpy as np

E, H = 32, 64
SEED, LR, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 64, 200000, 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))
def dsigmoid(y): return y * (1.0 - y)
def dtanh(y): return 1.0 - y * y

def main():
    card = json.load(open(sys.argv[1]))
    class_chars = card["class_chars"]
    C = card["classes"]
    # byte -> class index (0..C-1), unseen -> 0
    b2i = np.zeros(256, np.uint8)
    for idx, ch in enumerate(class_chars):
        b2i[ord(ch)] = idx

    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    n = len(X_bytes)
    X = np.zeros((n, 16), np.int32)
    y = np.zeros(n, np.int32)
    for i in range(n):
        X[i] = [b2i[b] for b in X_bytes[i]]
        y[i] = b2i[y_bytes[i][0]]

    rng = np.random.default_rng(SEED)
    # params
    embed = rng.normal(0, 0.01, (C, E)).astype(np.float32)
    W_z = rng.normal(0, math.sqrt(2.0/(E+H)), (E+H, H)).astype(np.float32)
    W_r = rng.normal(0, math.sqrt(2.0/(E+H)), (E+H, H)).astype(np.float32)
    W_h = rng.normal(0, math.sqrt(2.0/(E+H)), (E+H, H)).astype(np.float32)
    b_z = np.zeros(H, np.float32)
    b_r = np.zeros(H, np.float32)
    b_h = np.zeros(H, np.float32)
    W_out = rng.normal(0, math.sqrt(2.0/H), (H, C)).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [embed, W_z, W_r, W_h, b_z, b_r, b_h, W_out, b_out]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(idx)

            # forward
            h = np.zeros((bsz, H), np.float32)
            caches = []
            for step in range(16):
                x_t = embed[xb[:, step]]                 # (bsz, E)
                concat = np.concatenate([x_t, h], axis=1) # (bsz, E+H)
                z = sigmoid(concat @ W_z + b_z)
                r = sigmoid(concat @ W_r + b_r)
                concat_r = np.concatenate([x_t, r * h], axis=1)
                h_tilde = np.tanh(concat_r @ W_h + b_h)
                h = (1 - z) * h + z * h_tilde
                caches.append((x_t, h, z, r, h_tilde, concat, concat_r))
            logits = h @ W_out + b_out                   # (bsz, C)
            # softmax + cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(bsz), yb] + 1e-12).mean()
            dlogits = probs
            dlogits[np.arange(bsz), yb] -= 1.0
            dlogits /= bsz

            # backward output
            dW_out = h.T @ dlogits
            db_out = dlogits.sum(axis=0)
            dh = dlogits @ W_out.T

            # init grads
            g_emb = np.zeros_like(embed)
            g_Wz = np.zeros_like(W_z)
            g_Wr = np.zeros_like(W_r)
            g_Wh = np.zeros_like(W_h)
            g_bz = np.zeros_like(b_z)
            g_br = np.zeros_like(b_r)
            g_bh = np.zeros_like(b_h)

            # BPTT
            for step in reversed(range(16)):
                x_t, h_t, z, r, h_tilde, concat, concat_r = caches[step]
                # h_t = (1-z)*h_{t-1} + z*h_tilde
                dh_prev = dh * (1 - z)
                dz = dh * (h_tilde - (caches[step-1][1] if step>0 else 0))
                dh_tilde = dh * z

                # h_tilde = tanh(concat_r @ W_h + b_h)
                dt = dh_tilde * dtanh(h_tilde)
                g_Wh += concat_r.T @ dt
                g_bh += dt.sum(axis=0)
                dconcat_r = dt @ W_h.T
                dx_t2 = dconcat_r[:, :E]
                d_rh = dconcat_r[:, E:]

                # r * h_{t-1}
                h_prev = caches[step-1][1] if step>0 else 0
                dr = d_rh * h_prev
                dh_prev += d_rh * r

                # r = sigmoid(concat @ W_r + b_r)
                dsr = dr * dsigmoid(r)
                g_Wr += concat.T @ dsr
                g_br += dsr.sum(axis=0)
                dconcat_r = dsr @ W_r.T
                dx_t1 = dconcat_r[:, :E]
                dh_prev += dconcat_r[:, E:]

                # z = sigmoid(concat @ W_z + b_z)
                dsz = dz * dsigmoid(z)
                g_Wz += concat.T @ dsz
                g_bz += dsz.sum(axis=0)
                dconcat_z = dsz @ W_z.T
                dx_t1 += dconcat_z[:, :E]
                dh_prev += dconcat_z[:, E:]

                # accumulate embedding grad
                dx_t = dx_t1 + dx_t2
                for i in range(bsz):
                    g_emb[xb[i, step]] += dx_t[i]

                dh = dh_prev

            grads = [g_emb, g_Wz, g_Wr, g_Wh, g_bz, g_br, g_bh, dW_out, db_out]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<5I", 0x47525531, 1, E, H, C)
    out += b2i.tobytes()
    for arr in params:
        out += arr.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N */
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

static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanhf(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t*)wb;
    if (hd[0] != 0x47525531 || hd[1] != 1) { fprintf(stderr, "bad magic/version\n"); return 3; }
    int E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || E < 1 || H < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 20 + 256 + (size_t)C*E + 3*(size_t)(E+H)*H + 3*H + (size_t)H*C + C;
    if (nw != (long)(expected * 4)) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected*4); return 3; }

    unsigned char *map = wb + 20;
    float *p = (float*)(wb + 20 + 256);
    float *embed = p; p += C*E;
    float *W_z = p; p += (E+H)*H;
    float *W_r = p; p += (E+H)*H;
    float *W_h = p; p += (E+H)*H;
    float *b_z = p; p += H;
    float *b_r = p; p += H;
    float *b_h = p; p += H;
    float *W_out = p; p += H*C;
    float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *concat = malloc((E+H)*sizeof(float));
    float *concat_r = malloc((E+H)*sizeof(float));
    float *logits = malloc(C*sizeof(float));
    float *z = malloc(H*sizeof(float));
    float *r = malloc(H*sizeof(float));
    float *h_tilde = malloc(H*sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        memset(h, 0, H*sizeof(float));
        for (int step = 0; step < 16; step++) {
            int idx = map[xi[step]];
            float *e = embed + idx*E;
            /* concat = [e, h] */
            memcpy(concat, e, E*sizeof(float));
            memcpy(concat+E, h, H*sizeof(float));
            /* z = sigmoid(concat @ W_z + b_z) */
            for (int j = 0; j < H; j++) {
                float sum = b_z[j];
                for (int k = 0; k < E+H; k++) sum += concat[k] * W_z[k*H + j];
                z[j] = sigmoidf(sum);
            }
            /* r = sigmoid(concat @ W_r + b_r) */
            for (int j = 0; j < H; j++) {
                float sum = b_r[j];
                for (int k = 0; k < E+H; k++) sum += concat[k] * W_r[k*H + j];
                r[j] = sigmoidf(sum);
            }
            /* concat_r = [e, r*h] */
            memcpy(concat_r, e, E*sizeof(float));
            for (int j = 0; j < H; j++) concat_r[E+j] = r[j] * h[j];
            /* h_tilde = tanh(concat_r @ W_h + b_h) */
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k = 0; k < E+H; k++) sum += concat_r[k] * W_h[k*H + j];
                h_tilde[j] = tanhf(sum);
            }
            /* h = (1-z)*h + z*h_tilde */
            for (int j = 0; j < H; j++) h[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
        }
        /* logits = h @ W_out + b_out */
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[j*C + c];
            logits[c] = sum;
        }
        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```