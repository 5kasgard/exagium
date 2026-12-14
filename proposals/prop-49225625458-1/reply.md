```hypothesis
Family: label-cnn (character-level CNN with positional embeddings). 
Why: Fixed 16-byte context is a short sequence; a 1D CNN with kernel size 3 captures local n-gram patterns (like label-kn) but learns distributed representations and non-linear combinations, while global max-pooling aggregates positional information. Positional embeddings preserve order. This should exceed label-kn's 0.5157 by learning richer features; if dev accuracy ≤0.51, the hypothesis fails.
```

```python
"""Character CNN for next-byte prediction: 16-byte context -> 65 classes.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: shared byte embedding (256 x E) + positional embedding (16 x E) -> 1D conv (F filters, kernel 3, ReLU) -> global max pool -> linear (C).
Deterministic: seed 1, Adam lr=3e-3, L2=1e-4, batch=64, epochs min(100, ceil(600000/n)).
Weights format (little-endian):
  int32 magic=0x434E4E31, d=16, E, F, C
  float32 byte_emb[256*E], pos_emb[16*E]
  float32 conv_w[F*E*3], conv_b[F]
  float32 fc_w[F*C], fc_b[C]"""
import json, math, struct, sys

import numpy as np

E = 32        # embedding dim
F = 128       # conv filters
K = 3         # kernel size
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
    d = X.shape[1]          # 16
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters
    byte_emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    pos_emb  = (rng.uniform(-1, 1, (d, E)) * math.sqrt(6.0 / (d + E))).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (F, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [byte_emb, pos_emb, conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute embedded sequences: (n, d, E)
    def embed(Xbatch):
        # Xbatch: (B, d) uint8
        B = Xbatch.shape[0]
        # byte embeddings
        be = byte_emb[Xbatch]                     # (B, d, E)
        # positional embeddings (broadcast)
        pe = pos_emb[None, :, :]                  # (1, d, E)
        return be + pe                            # (B, d, E)

    def forward(emb_seq):
        # emb_seq: (B, d, E)
        B = emb_seq.shape[0]
        # conv: valid padding -> (B, d-K+1, F)
        out = np.zeros((B, d - K + 1, F), np.float32)
        for f in range(F):
            for kk in range(K):
                out[:, :, f] += emb_seq[:, kk:kk + d - K + 1, :] @ conv_w[f, :, kk]
            out[:, :, f] += conv_b[f]
        np.maximum(out, 0, out=out)               # ReLU
        # global max pool over time -> (B, F)
        pooled = out.max(axis=1)
        # fc
        logits = pooled @ fc_w + fc_b             # (B, C)
        return logits, out, pooled

    def backward(emb_seq, out_conv, pooled, grad_logits):
        # grad_logits: (B, C)
        B = emb_seq.shape[0]
        # fc grads
        grad_fc_w = pooled.T @ grad_logits        # (F, C)
        grad_fc_b = grad_logits.sum(axis=0)       # (C,)
        grad_pooled = grad_logits @ fc_w.T        # (B, F)

        # max-pool grad: route to max positions
        grad_conv = np.zeros_like(out_conv)       # (B, d-K+1, F)
        # argmax over time for each filter
        for b in range(B):
            for f in range(F):
                t = out_conv[b, :, f].argmax()
                grad_conv[b, t, f] = grad_pooled[b, f]

        # ReLU grad
        grad_conv[out_conv <= 0] = 0

        # conv grads
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = grad_conv.sum(axis=(0, 1))  # (F,)
        grad_emb = np.zeros_like(emb_seq)         # (B, d, E)

        for f in range(F):
            for kk in range(K):
                # emb_seq[:, kk:kk+d-K+1, :].T @ grad_conv[:, :, f] -> (E,)
                grad_conv_w[f, :, kk] = emb_seq[:, kk:kk + d - K + 1, :].transpose(0, 2, 1).reshape(E, -1) @ grad_conv[:, :, f].ravel()
                # accumulate grad_emb
                grad_emb[:, kk:kk + d - K + 1, :] += grad_conv[:, :, f][:, :, None] * conv_w[f, :, kk][None, None, :]

        # L2 regularization
        grad_byte_emb = np.zeros_like(byte_emb)
        grad_pos_emb = np.zeros_like(pos_emb)
        # scatter grad_emb to byte_emb and pos_emb
        for b in range(B):
            for i in range(d):
                v = Xbatch[b, i]
                grad_byte_emb[v] += grad_emb[b, i]
                grad_pos_emb[i] += grad_emb[b, i]

        grads = [grad_byte_emb, grad_pos_emb, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
        return grads

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xbatch, ybatch = X[idx], y[idx]
            B = len(Xbatch)
            emb_seq = embed(Xbatch)
            logits, out_conv, pooled = forward(emb_seq)
            # softmax + cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), ybatch] -= 1.0
            grad_logits = (probs / B).astype(np.float32)

            grads = backward(emb_seq, out_conv, pooled, grad_logits)
            # add L2
            for i, p in enumerate(params):
                grads[i] += L2 * p

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x434E4E31  # 'CNN1'
    hdr = struct.pack("<5i", magic, d, E, F, C)
    out = bytearray()
    out += hdr
    out += byte_emb.astype("<f4").tobytes()
    out += pos_emb.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Character CNN inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte class index. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], C = hd[4];
    if (d != 16 || E <= 0 || F <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20
        + 256L * E * 4
        + 16L * E * 4
        + (long)F * E * 3 * 4
        + (long)F * 4
        + (long)F * C * 4
        + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *byte_emb = (const float *)(hd + 5);
    const float *pos_emb  = byte_emb + 256L * E;
    const float *conv_w   = pos_emb  + 16L * E;
    const float *conv_b   = conv_w   + (long)F * E * 3;
    const float *fc_w     = conv_b   + F;
    const float *fc_b     = fc_w     + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_seq = malloc(16 * E * sizeof(float));
    float *conv_out = malloc(14 * F * sizeof(float));  // d-K+1 = 14
    float *pooled   = malloc(F * sizeof(float));
    float *logits   = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        /* embed: emb_seq[t][e] = byte_emb[xi[t]][e] + pos_emb[t][e] */
        for (int t = 0; t < 16; t++) {
            const float *be = byte_emb + (long)xi[t] * E;
            const float *pe = pos_emb  + (long)t * E;
            float *dst = emb_seq + t * E;
            for (int e = 0; e < E; e++) dst[e] = be[e] + pe[e];
        }

        /* conv: valid, kernel 3, ReLU */
        for (int f = 0; f < F; f++) {
            const float *wf = conv_w + (long)f * E * 3;
            for (int t = 0; t < 14; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < 3; kk++) {
                    const float *wfk = wf + kk * E;
                    const float *in  = emb_seq + (t + kk) * E;
                    for (int e = 0; e < E; e++) sum += in[e] * wfk[e];
                }
                conv_out[t * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        /* global max pool over time */
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f];
            for (int t = 1; t < 14; t++) {
                float v = conv_out[t * F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        /* fc */
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * fc_w[(long)f * C + c];
            logits[c] = sum;
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb_seq); free(conv_out); free(pooled); free(logits);
    return 0;
}
```