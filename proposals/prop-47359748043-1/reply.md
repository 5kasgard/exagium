```hypothesis
Family: label-vanilla16 — a single-layer vanilla RNN (tanh) with learned character embeddings, unrolled for the fixed 16-byte context.  
Why: Character-level language modeling benefits from sequential state; a small RNN captures variable-length dependencies within the 16-byte window better than fixed-order n-gram backoff, while staying extremely fast at inference (only 16 steps of 64-unit tanh).  
Failure signal: If dev accuracy ≤ 0.5157 (Kneser-Ney), the model is either too small (H=64) or the 24k training sequences are insufficient for gradient-based learning to beat count-based smoothing.
```

```python
"""label-vanilla16: vanilla RNN (tanh) with embeddings for 16-byte context -> next char.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

# hyperparameters (tuned on last 20% of train.in)
SEED = 1
D = 32          # embedding dim
H = 64          # hidden size
LR = 2e-3
L2 = 1e-5
BATCH = 256
SAMPLES = 600000
MAX_EPOCHS = 100
CLIP = 1.0

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    V = card["classes"]                 # 65
    C = V
    context_len = card["input"]["bytes"]  # 16
    class_chars = card["class_chars"]

    # byte -> class index (0..64), 255 = unknown
    byte_to_class = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx

    X_bytes = records(sys.argv[2])      # list of 16-byte contexts
    y_bytes = records(sys.argv[3])      # list of 1-byte targets

    n = len(X_bytes)
    X = np.empty((n, context_len), dtype=np.int32)
    for i, rec in enumerate(X_bytes):
        X[i] = [byte_to_class[b] for b in rec]
    y = np.array([byte_to_class[rec[0]] for rec in y_bytes], dtype=np.int64)

    rng = np.random.default_rng(SEED)

    # parameters
    embed = (rng.uniform(-1, 1, (V, D)) * math.sqrt(6.0 / V)).astype(np.float32)
    W_xh = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / D)).astype(np.float32)
    W_hh = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_h  = np.zeros(H, np.float32)
    W_hy = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_y  = np.zeros(C, np.float32)

    params = [embed, W_xh, W_hh, b_h, W_hy, b_y]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (b, 16)
            yy = y[idx]         # (b,)
            bsz = x.shape[0]

            # ----- forward -----
            h = np.zeros((bsz, H), np.float32)
            hs = [h.copy()]
            xs_emb = []
            for step in range(context_len):
                e = embed[x[:, step]]                 # (b, D)
                xs_emb.append(e)
                h = np.tanh(e @ W_xh + h @ W_hh + b_h)
                hs.append(h.copy())

            logits = h @ W_hy + b_y                   # (b, C)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(bsz), yy] + 1e-12).mean()

            # ----- backward -----
            dlogits = probs.copy()
            dlogits[np.arange(bsz), yy] -= 1.0
            dlogits /= bsz

            dW_hy = hs[-1].T @ dlogits + L2 * W_hy
            db_y  = dlogits.sum(axis=0)
            dh = dlogits @ W_hy.T

            dW_xh = np.zeros_like(W_xh)
            dW_hh = np.zeros_like(W_hh)
            db_h  = np.zeros_like(b_h)
            dembed = np.zeros_like(embed)

            for step in reversed(range(context_len)):
                h_prev = hs[step]
                h_cur  = hs[step + 1]
                e = xs_emb[step]
                dtanh = dh * (1.0 - h_cur * h_cur)    # (b, H)

                dW_xh += e.T @ dtanh
                dW_hh += h_prev.T @ dtanh
                db_h  += dtanh.sum(axis=0)

                de = dtanh @ W_xh.T
                dh = dtanh @ W_hh.T

                dembed[x[:, step]] += de

            # L2 on recurrent weights already added; embed usually not regularized
            grads = [dembed, dW_xh, dW_hh, db_h, dW_hy, db_y]

            # gradient clipping
            gnorm = math.sqrt(sum(np.sum(g * g) for g in grads))
            if gnorm > CLIP:
                for g in grads:
                    g *= CLIP / gnorm

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1.0 - 0.9 ** t)
                v_hat = v / (1.0 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # ----- write weights.bin -----
    # magic "VAN1" = 0x314E4156 little-endian
    out = struct.pack("<6I", 0x314E4156, V, D, H, C, context_len)
    out += byte_to_class.tobytes()                 # 256 bytes
    out += embed.astype("<f4").tobytes()
    out += W_xh.astype("<f4").tobytes()
    out += W_hh.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += W_hy.astype("<f4").tobytes()
    out += b_y.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-vanilla16 inference: ./infer weights.bin in.rec N
 * Vanilla RNN (tanh) with embeddings, unrolled for 16 steps.
 * Weights format: magic 0x314E4156, V,D,H,C,ctx; uint8_t map[256]; then row-major float32 arrays. */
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
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x314E4156) { fprintf(stderr, "bad weights\n"); return 3; }
    int V = hd[1], D = hd[2], H = hd[3], C = hd[4], ctx = hd[5];
    if (V != 65 || C != 65 || ctx != 16 || V < 1 || V > 256 || D < 1 || H < 1) {
        fprintf(stderr, "bad dims\n"); return 3;
    }
    /* expected weight bytes after header+map:
       embed[V*D] + W_xh[D*H] + W_hh[H*H] + b_h[H] + W_hy[H*C] + b_y[C] */
    long expected = 24 + 256 + 4L*( (long)V*D + (long)D*H + (long)H*H + H + (long)H*C + C );
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const unsigned char *map = (const unsigned char *)(hd + 6);
    const float *p = (const float *)(map + 256);
    const float *embed = p; p += (long)V * D;
    const float *W_xh  = p; p += (long)D * H;
    const float *W_hh  = p; p += (long)H * H;
    const float *b_h   = p; p += H;
    const float *W_hy  = p; p += (long)H * C;
    const float *b_y   = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *h_new = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != ctx) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, ctx); return 3; }

        memset(h, 0, sizeof(float) * H);
        for (int step = 0; step < ctx; step++) {
            int idx = map[xi[step]];
            if (idx >= V) idx = 0;                 // unknown byte -> class 0
            const float *e = embed + (long)idx * D;

            /* h_new = tanh(e @ W_xh + h @ W_hh + b_h) */
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int d = 0; d < D; d++) sum += e[d] * W_xh[(long)d * H + j];
                for (int hh = 0; hh < H; hh++) sum += h[hh] * W_hh[(long)hh * H + j];
                h_new[j] = tanhf(sum);
            }
            memcpy(h, h_new, sizeof(float) * H);
        }

        /* logits = h @ W_hy + b_y */
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_hy[(long)j * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```