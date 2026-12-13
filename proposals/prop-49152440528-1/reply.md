```hypothesis
Family: label-transformer (tiny 1-block transformer with learned positional embeddings).
Why: Character-level language modeling benefits from attention over the 16-byte context; a single transformer block adds minimal parameters (≈70k) and inference cost while capturing positional dependencies that n-grams and MLPs miss. The 16-byte context is short enough that self-attention is cheap (256 pairs) and can be heavily optimized in C.
Failure signal: If dev accuracy ≤ 0.5157 (label-kn) or inference cost exceeds label-gbdt (≈130k Ir/item), the family does not justify its complexity.
```

```python
"""label-transformer: tiny transformer for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: embed(256→64) + learned pos(16→64) → 1 transformer block
  (4-head attn, LN, FFN 64→256→64, LN) → last token → linear(64→65).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights exported as flat float32 arrays in fixed order (see infer.c)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on validation split)
D_MODEL = 64
N_HEADS = 4
FF_DIM = 256
SEQ_LEN = 16
VOCAB = 256
CLASSES = 65
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

HEAD_DIM = D_MODEL // N_HEADS
assert D_MODEL % N_HEADS == 0

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)

def layernorm(x, gamma, beta, eps=1e-5):
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return gamma * (x - mean) / np.sqrt(var + eps) + beta

def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))

class Transformer:
    def __init__(self, rng):
        # Embeddings
        self.emb = (rng.uniform(-1, 1, (VOCAB, D_MODEL)) * math.sqrt(6.0 / VOCAB)).astype(np.float32)
        self.pos = (rng.uniform(-1, 1, (SEQ_LEN, D_MODEL)) * math.sqrt(6.0 / SEQ_LEN)).astype(np.float32)
        # Attention projections
        self.qkv_w = (rng.uniform(-1, 1, (D_MODEL, 3 * D_MODEL)) * math.sqrt(6.0 / D_MODEL)).astype(np.float32)
        self.qkv_b = np.zeros(3 * D_MODEL, np.float32)
        self.attn_out_w = (rng.uniform(-1, 1, (D_MODEL, D_MODEL)) * math.sqrt(6.0 / D_MODEL)).astype(np.float32)
        self.attn_out_b = np.zeros(D_MODEL, np.float32)
        self.ln1_g = np.ones(D_MODEL, np.float32)
        self.ln1_b = np.zeros(D_MODEL, np.float32)
        # FFN
        self.ff1_w = (rng.uniform(-1, 1, (D_MODEL, FF_DIM)) * math.sqrt(6.0 / D_MODEL)).astype(np.float32)
        self.ff1_b = np.zeros(FF_DIM, np.float32)
        self.ff2_w = (rng.uniform(-1, 1, (FF_DIM, D_MODEL)) * math.sqrt(6.0 / FF_DIM)).astype(np.float32)
        self.ff2_b = np.zeros(D_MODEL, np.float32)
        self.ln2_g = np.ones(D_MODEL, np.float32)
        self.ln2_b = np.zeros(D_MODEL, np.float32)
        # Output head
        self.out_w = (rng.uniform(-1, 1, (D_MODEL, CLASSES)) * math.sqrt(6.0 / D_MODEL)).astype(np.float32)
        self.out_b = np.zeros(CLASSES, np.float32)

        self.params = [self.emb, self.pos, self.qkv_w, self.qkv_b, self.attn_out_w, self.attn_out_b,
                       self.ln1_g, self.ln1_b, self.ff1_w, self.ff1_b, self.ff2_w, self.ff2_b,
                       self.ln2_g, self.ln2_b, self.out_w, self.out_b]
        self.state = [(np.zeros_like(p), np.zeros_like(p)) for p in self.params]

    def forward(self, x_idx):
        # x_idx: (B, SEQ_LEN) uint8
        B = x_idx.shape[0]
        # Embedding + positional
        h = self.emb[x_idx] + self.pos[None, :, :]  # (B, 16, 64)
        # Attention
        qkv = h @ self.qkv_w + self.qkv_b  # (B, 16, 192)
        q, k, v = np.split(qkv, 3, axis=-1)  # each (B, 16, 64)
        # Multi-head
        q = q.reshape(B, SEQ_LEN, N_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)  # (B, H, 16, 16)
        k = k.reshape(B, SEQ_LEN, N_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        v = v.reshape(B, SEQ_LEN, N_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        attn = q @ k.transpose(0, 1, 3, 2) / math.sqrt(HEAD_DIM)  # (B, H, 16, 16)
        attn = softmax(attn, axis=-1)
        out = attn @ v  # (B, H, 16, 16)
        out = out.transpose(0, 2, 1, 3).reshape(B, SEQ_LEN, D_MODEL)
        out = out @ self.attn_out_w + self.attn_out_b
        h = h + out
        h = layernorm(h, self.ln1_g, self.ln1_b)
        # FFN
        ffn = gelu(h @ self.ff1_w + self.ff1_b)
        ffn = ffn @ self.ff2_w + self.ff2_b
        h = h + ffn
        h = layernorm(h, self.ln2_g, self.ln2_b)
        # Last token
        last = h[:, -1, :]  # (B, 64)
        logits = last @ self.out_w + self.out_b  # (B, 65)
        return logits, (h, q, k, v, attn, out, ffn, last)

    def backward(self, x_idx, y, logits, cache, lr, t):
        B = x_idx.shape[0]
        h, q, k, v, attn, attn_out, ffn, last = cache
        # Output gradient
        probs = softmax(logits)
        probs[np.arange(B), y] -= 1.0
        dlogits = probs / B  # (B, 65)
        # Output head
        dout_w = last.T @ dlogits
        dout_b = dlogits.sum(0)
        dlast = dlogits @ self.out_w.T  # (B, 64)
        # LN2
        dln2 = dlast
        dln2_g = np.sum(dln2 * (h[:, -1] - np.mean(h[:, -1], axis=-1, keepdims=True)) / np.sqrt(np.var(h[:, -1], axis=-1, keepdims=True) + 1e-5), axis=0)
        dln2_b = np.sum(dln2, axis=0)
        dffn = dln2  # (B, 64)
        # FFN2
        dff2_w = ffn.T @ dffn
        dff2_b = dffn.sum(0)
        dffn_hidden = dffn @ self.ff2_w.T  # (B, 256)
        # GeLU
        ffn_pre = h @ self.ff1_w + self.ff1_b
        gelu_grad = 0.5 * (1 + np.tanh(np.sqrt(2/np.pi)*(ffn_pre + 0.044715*ffn_pre**3))) \
                    + 0.5 * ffn_pre * (1 - np.tanh(np.sqrt(2/np.pi)*(ffn_pre + 0.044715*ffn_pre**3))**2) \
                    * np.sqrt(2/np.pi) * (1 + 3*0.044715*ffn_pre**2)
        dff1 = dffn_hidden * gelu_grad  # (B, 256)
        dff1_w = h.T @ dff1
        dff1_b = dff1.sum(0)
        dh = dff1 @ self.ff1_w.T + dln2  # (B, 64) residual from LN2
        # LN1
        dln1 = dh
        dln1_g = np.sum(dln1 * (h - np.mean(h, axis=-1, keepdims=True)) / np.sqrt(np.var(h, axis=-1, keepdims=True) + 1e-5), axis=(0,1))
        dln1_b = np.sum(dln1, axis=(0,1))
        d_attn_out = dln1  # (B, 16, 64)
        # Attn out projection
        dattn_out_w = h.transpose(0,2,1).reshape(-1, D_MODEL).T @ d_attn_out.reshape(-1, D_MODEL)
        dattn_out_b = d_attn_out.sum(axis=(0,1))
        dout = d_attn_out @ self.attn_out_w.T  # (B, 16, 64)
        # Reshape for heads
        dout = dout.reshape(B, SEQ_LEN, N_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)  # (B, H, 16, 16)
        # Attention backward
        dv = attn.transpose(0,1,3,2) @ dout  # (B, H, 16, 16)
        dattn = dout @ v.transpose(0,1,3,2)  # (B, H, 16, 16)
        # Softmax backward
        dattn = attn * (dattn - np.sum(attn * dattn, axis=-1, keepdims=True)) / math.sqrt(HEAD_DIM)
        dq = dattn @ k
        dk = dattn.transpose(0,1,3,2) @ q
        # Merge heads
        dq = dq.transpose(0,2,1,3).reshape(B, SEQ_LEN, D_MODEL)
        dk = dk.transpose(0,2,1,3).reshape(B, SEQ_LEN, D_MODEL)
        dv = dv.transpose(0,2,1,3).reshape(B, SEQ_LEN, D_MODEL)
        # QKV projections
        dqkv = np.concatenate([dq, dk, dv], axis=-1)  # (B, 16, 192)
        dqkv_w = h.transpose(0,2,1).reshape(-1, D_MODEL).T @ dqkv.reshape(-1, 3*D_MODEL)
        dqkv_b = dqkv.sum(axis=(0,1))
        dh = dqkv @ self.qkv_w.T + d_attn_out  # residual from attention
        # Embedding + positional
        demb = np.zeros_like(self.emb)
        dpos = np.zeros_like(self.pos)
        for b in range(B):
            for t in range(SEQ_LEN):
                demb[x_idx[b, t]] += dh[b, t]
                dpos[t] += dh[b, t]
        # Pack gradients
        grads = [demb, dpos, dqkv_w, dqkv_b, dattn_out_w, dattn_out_b,
                 dln1_g, dln1_b, dff1_w, dff1_b, dff2_w, dff2_b,
                 dln2_g, dln2_b, dout_w, dout_b]
        # Adam update
        for i, (p, gr) in enumerate(zip(self.params, grads)):
            gr = gr.astype(np.float32) + L2 * p
            m, v = self.state[i]
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    def save(self, path):
        # Order must match infer.c
        out = bytearray()
        out += struct.pack("<7i", 0x5452464D, D_MODEL, N_HEADS, FF_DIM, SEQ_LEN, VOCAB, CLASSES)  # magic, dims
        for p in self.params:
            out += p.astype("<f4").tobytes()
        open(path, "wb").write(out)

def evaluate(model, X, y):
    logits, _ = model.forward(X)
    pred = np.argmax(logits, axis=1)
    return np.mean(pred == y)

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X_all)
    split = int(0.8 * n)
    X_train, y_train = X_all[:split], y_all[:split]
    X_val, y_val = X_all[split:], y_all[split:]
    rng = np.random.default_rng(SEED)
    model = Transformer(rng)
    best_val = 0.0
    best_params = None
    t = 0
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_train)))):
        order = rng.permutation(len(X_train))
        for s in range(0, len(X_train), BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_train[idx], y_train[idx]
            logits, cache = model.forward(xb)
            model.backward(xb, yb, logits, cache, LR, t+1)
            t += 1
        val_acc = evaluate(model, X_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in model.params]
    # Retrain on full data with best params (or just use last epoch if no validation improvement)
    if best_params is not None:
        model.params = best_params
    # Final training on full data (one more epoch for stability)
    order = rng.permutation(n)
    for s in range(0, n, BATCH):
        idx = order[s:s+BATCH]
        xb, yb = X_all[idx], y_all[idx]
        logits, cache = model.forward(xb)
        model.backward(xb, yb, logits, cache, LR, t+1)
        t += 1
    model.save(sys.argv[4])

if __name__ == "__main__":
    main()
```

```c
/* label-transformer inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format (float32, little-endian):
 *   int32 magic=0x5452464D, d_model, n_heads, ff_dim, seq_len, vocab, classes
 *   float32 emb[vocab][d_model], pos[seq_len][d_model],
 *   qkv_w[d_model][3*d_model], qkv_b[3*d_model],
 *   attn_out_w[d_model][d_model], attn_out_b[d_model],
 *   ln1_g[d_model], ln1_b[d_model],
 *   ff1_w[d_model][ff_dim], ff1_b[ff_dim],
 *   ff2_w[ff_dim][d_model], ff2_b[d_model],
 *   ln2_g[d_model], ln2_b[d_model],
 *   out_w[d_model][classes], out_b[classes] */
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
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

#define MAX(a,b) ((a)>(b)?(a):(b))
#define MIN(a,b) ((a)<(b)?(a):(b))

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 28 || hd[0] != 0x5452464D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int D = hd[1], H = hd[2], FF = hd[3], SEQ = hd[4], VOCAB = hd[5], CLASSES = hd[6];
    if (SEQ != 16 || VOCAB != 256 || CLASSES != 65 || H > D || D % H != 0) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    int HD = D / H;
    const float *p = (const float *)(hd + 7);
    const float *emb = p; p += VOCAB * D;
    const float *pos_emb = p; p += SEQ * D;
    const float *qkv_w = p; p += D * 3 * D;
    const float *qkv_b = p; p += 3 * D;
    const float *attn_out_w = p; p += D * D;
    const float *attn_out_b = p; p += D;
    const float *ln1_g = p; p += D;
    const float *ln1_b = p; p += D;
    const float *ff1_w = p; p += D * FF;
    const float *ff1_b = p; p += FF;
    const float *ff2_w = p; p += FF * D;
    const float *ff2_b = p; p += D;
    const float *ln2_g = p; p += D;
    const float *ln2_b = p; p += D;
    const float *out_w = p; p += D * CLASSES;
    const float *out_b = p; p += CLASSES;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(D * sizeof(float));
    float *q = malloc(H * SEQ * HD * sizeof(float));
    float *k = malloc(H * SEQ * HD * sizeof(float));
    float *v = malloc(H * SEQ * HD * sizeof(float));
    float *attn = malloc(H * SEQ * SEQ * sizeof(float));
    float *attn_out = malloc(SEQ * D * sizeof(float));
    float *ffn = malloc(FF * sizeof(float));
    float *last = malloc(D * sizeof(float));
    float *logits = malloc(CLASSES * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t klen; const unsigned char *xi = next_rec(x, nx, &pos, &klen);
        if (klen != (uint32_t)SEQ) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, klen, SEQ); return 3; }

        // Embedding + positional
        for (int t = 0; t < SEQ; t++) {
            int idx = xi[t];
            const float *e = emb + idx * D;
            const float *pe = pos_emb + t * D;
            for (int d = 0; d < D; d++) h[t * D + d] = e[d] + pe[d];
        }

        // QKV projections
        for (int t = 0; t < SEQ; t++) {
            const float *ht = h + t * D;
            for (int d = 0; d < 3*D; d++) {
                float sum = qkv_b[d];
                for (int c = 0; c < D; c++) sum += ht[c] * qkv_w[c * 3*D + d];
                if (d < D) q[t * D + d] = sum;
                else if (d < 2*D) k[t * D + (d-D)] = sum;
                else v[t * D + (d-2*D)] = sum;
            }
        }

        // Multi-head attention
        for (int h_i = 0; h_i < H; h_i++) {
            for (int t = 0; t < SEQ; t++) {
                for (int s = 0; s < SEQ; s++) {
                    float sum = 0.0f;
                    for (int d = 0; d < HD; d++) {
                        sum += q[(h_i*SEQ + t)*HD + d] * k[(h_i*SEQ + s)*HD + d];
                    }
                    attn[(h_i*SEQ + t)*SEQ + s] = sum / sqrtf((float)HD);
                }
            }
            // Softmax per query
            for (int t = 0; t < SEQ; t++) {
                float maxv = -1e30f;
                for (int s = 0; s < SEQ; s++) maxv = MAX(maxv, attn[(h_i*SEQ + t)*SEQ + s]);
                float sum = 0.0f;
                for (int s = 0; s < SEQ; s++) {
                    float v = expf(attn[(h_i*SEQ + t)*SEQ + s] - maxv);
                    attn[(h_i*SEQ + t)*SEQ + s] = v;
                    sum += v;
                }
                for (int s = 0; s < SEQ; s++) attn[(h_i*SEQ + t)*SEQ + s] /= sum;
            }
            // Weighted sum
            for (int t = 0; t < SEQ; t++) {
                for (int d = 0; d < HD; d++) {
                    float sum = 0.0f;
                    for (int s = 0; s < SEQ; s++) sum += attn[(h_i*SEQ + t)*SEQ + s] * v[(h_i*SEQ + s)*HD + d];
                    attn_out[t * D + h_i*HD + d] = sum;
                }
            }
        }

        // Attention output projection + residual + LN1
        for (int t = 0; t < SEQ; t++) {
            for (int d = 0; d < D; d++) {
                float sum = attn_out_b[d];
                for (int c = 0; c < D; c++) sum += attn_out[t * D + c] * attn_out_w[c * D + d];
                h[t * D + d] += sum; // residual
            }
            // LN1
            float mean = 0.0f, var = 0.0f;
            for (int d = 0; d < D; d++) mean += h[t * D + d];
            mean /= D;
            for (int d = 0; d < D; d++) { float diff = h[t * D + d] - mean; var += diff * diff; }
            var = var / D + 1e-5f;
            float ivar = 1.0f / sqrtf(var);
            for (int d = 0; d < D; d++) h[t * D + d] = ln1_g[d] * (h[t * D + d] - mean) * ivar + ln1_b[d];
        }

        // FFN (only last token needed for output, but we compute all for residual)
        for (int t = 0; t < SEQ; t++) {
            // ff1
            for (int d = 0; d < FF; d++) {
                float sum = ff1_b[d];
                for (int c = 0; c < D; c++) sum += h[t * D + c] * ff1_w[c * FF + d];
                // GeLU
                float x = sum;
                float tanh_arg = 0.7978845608028654f * (x + 0.044715f * x * x * x);
                float tanh_val = tanhf(tanh_arg);
                ffn[d] = 0.5f * x * (1.0f + tanh_val);
            }
            // ff2
            for (int d = 0; d < D; d++) {
                float sum = ff2_b[d];
                for (int c = 0; c < FF; c++) sum += ffn[c] * ff2_w[c * D + d];
                h[t * D + d] += sum; // residual
            }
            // LN2
            float mean = 0.0f, var = 0.0f;
            for (int d = 0; d < D; d++) mean += h[t * D + d];
            mean /= D;
            for (int d = 0; d < D; d++) { float diff = h[t * D + d] - mean; var += diff * diff; }
            var = var / D + 1e-5f;
            float ivar = 1.0f / sqrtf(var);
            for (int d = 0; d < D; d++) h[t * D + d] = ln2_g[d] * (h[t * D + d] - mean) * ivar + ln2_b[d];
        }

        // Last token -> output
        for (int d = 0; d < D; d++) last[d] = h[(SEQ-1)*D + d];
        for (int c = 0; c < CLASSES; c++) {
            float sum = out_b[c];
            for (int d = 0; d < D; d++) sum += last[d] * out_w[d * CLASSES + c];
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < CLASSES; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```