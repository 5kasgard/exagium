```hypothesis
Family: label-conv1d — a tiny 1D CNN with shared byte embedding, kernel=3, 16 channels, ReLU, global average pooling, and a 2-class linear head. Anomalies (spikes, level shifts, frequency changes) are local temporal patterns; weight-sharing convolutions detect them more efficiently than per-position independent tables. If dev accuracy does not exceed label-linear, the task may not benefit from local translation-invariant features or the model is too small.
```
```python
"""label-conv1d: 1D CNN with shared byte embedding for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: Embedding(256→8) → Conv1d(k=3, in=8, out=16, pad=1) → ReLU → GlobalAvgPool → Linear(16→2).
Deterministic, single-thread, numpy only. Exports flat binary weights."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
EMBED_DIM, CONV_OUT, KERNEL = 8, 16, 3
PAD = KERNEL // 2
MAGIC = 0x434F4E56  # 'CONV'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    """logits: (B, C), y: (B,) int. Returns dlogits (B, C)."""
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return (probs / B).astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)
    # Embedding: 256 x EMBED_DIM
    embed = (rng.uniform(-1, 1, (256, EMBED_DIM)) * math.sqrt(6.0 / 256)).astype(np.float32)
    # Conv: KERNEL x EMBED_DIM x CONV_OUT
    conv_w = (rng.uniform(-1, 1, (KERNEL, EMBED_DIM, CONV_OUT)) * math.sqrt(6.0 / (KERNEL * EMBED_DIM))).astype(np.float32)
    conv_b = np.zeros(CONV_OUT, np.float32)
    # FC: CONV_OUT x C
    fc_w = (rng.uniform(-1, 1, (CONV_OUT, C)) * math.sqrt(6.0 / CONV_OUT)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [embed, conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_bytes[idx]          # (B, 64)
            yy = y[idx]                # (B,)
            B = xb.shape[0]

            # Forward
            # Embed: (B, 64, EMBED_DIM)
            x_emb = embed[xb]                       # (B, 64, E)
            # Conv1d with padding=1
            # Pad: (B, 64+2, E)
            x_pad = np.pad(x_emb, ((0,0), (PAD, PAD), (0,0)), mode='constant')
            # Conv: for each position, sum over kernel
            # (B, 64, CONV_OUT)
            conv_out = np.zeros((B, 64, CONV_OUT), np.float32)
            for k in range(KERNEL):
                conv_out += x_pad[:, k:k+64, :] @ conv_w[k]  # (B, 64, E) @ (E, CO) -> (B, 64, CO)
            conv_out += conv_b
            # ReLU
            h = np.maximum(conv_out, 0.0)
            # Global average pool over 64 positions
            pooled = h.mean(axis=1)                 # (B, CONV_OUT)
            # FC
            logits = pooled @ fc_w + fc_b           # (B, C)

            # Loss grad
            dlogits = softmax_cross_entropy_grad(logits, yy)   # (B, C)

            # Backward
            # FC grads
            dfc_w = pooled.T @ dlogits + L2 * fc_w   # (CO, C)
            dfc_b = dlogits.sum(axis=0)              # (C,)
            dpooled = dlogits @ fc_w.T               # (B, CO)

            # Pool grad: divide by 64
            dh = dpooled[:, None, :] / 64.0          # (B, 1, CO) -> broadcast to (B, 64, CO)
            # ReLU grad
            dh = dh * (h > 0).astype(np.float32)     # (B, 64, CO)

            # Conv grads
            dconv_w = np.zeros_like(conv_w)
            dconv_b = dh.sum(axis=(0,1))             # (CO,)
            dx_pad = np.zeros_like(x_pad)
            for k in range(KERNEL):
                # dconv_w[k] = x_pad[:, k:k+64, :].transpose(0,2,1) @ dh  # (B, E, 64) @ (B, 64, CO) -> (E, CO)
                # Actually: sum over batch and position
                # x_pad[:, k:k+64, :] is (B, 64, E), dh is (B, 64, CO)
                # We want sum_b sum_p x_pad[b,p,:] * dh[b,p,:] -> (E, CO)
                dconv_w[k] = np.einsum('bpe,bpc->ec', x_pad[:, k:k+64, :], dh) + L2 * conv_w[k]
                # dx_pad[:, k:k+64, :] += dh @ conv_w[k].T
                dx_pad[:, k:k+64, :] += dh @ conv_w[k].T
            # dx_emb = dx_pad[:, PAD:PAD+64, :]
            dx_emb = dx_pad[:, PAD:PAD+64, :]

            # Embedding grads: scatter-add
            dembed = np.zeros_like(embed)
            np.add.at(dembed, xb, dx_emb)

            grads = [dembed, dconv_w, dconv_b, dfc_w, dfc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Format: magic, d, EMBED_DIM, CONV_OUT, KERNEL, C
    # Then embed[256][EMBED_DIM], conv_w[KERNEL][EMBED_DIM][CONV_OUT], conv_b[CONV_OUT], fc_w[CONV_OUT][C], fc_b[C]
    header = struct.pack("<6i", MAGIC, d, EMBED_DIM, CONV_OUT, KERNEL, C)
    out = header
    out += embed.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * 1D CNN: Embed(256->8) -> Conv1d(k=3, 8->16, pad=1) -> ReLU -> GlobalAvgPool -> Linear(16->2)
 * Output: one byte per record (class 0 or 1). */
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
    if (nw < 24 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], CO = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || E != 8 || CO != 16 || K != 3 || C != 2) {
        fprintf(stderr, "unexpected dims: d=%d E=%d CO=%d K=%d C=%d\n", d, E, CO, K, C); return 3;
    }
    long expected = 24 + 4L*(256*E + K*E*CO + CO + CO*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *embed = (const float *)(hd + 6);
    const float *conv_w = embed + 256 * E;
    const float *conv_b = conv_w + K * E * CO;
    const float *fc_w = conv_b + CO;
    const float *fc_b = fc_w + CO * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * 64 * CO);   // conv output (64, CO)
    float *pooled = malloc(sizeof(float) * CO);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embed: xi[64] -> emb[64][E]
        // We'll compute conv directly from embedded values without storing full emb matrix
        // For each position p in 0..63, for each output channel oc:
        //   acc = conv_b[oc]
        //   for kk in 0..2 (kernel idx -1,0,1):
        //     pos_in = p + kk - 1
        //     if 0 <= pos_in < 64:
        //       byte_val = xi[pos_in]
        //       for ic in 0..E-1:
        //         acc += embed[byte_val*E + ic] * conv_w[kk*E*CO + ic*CO + oc]
        //   h[p*CO + oc] = acc > 0 ? acc : 0

        for (int p = 0; p < 64; p++) {
            for (int oc = 0; oc < CO; oc++) {
                float acc = conv_b[oc];
                for (int kk = 0; kk < K; kk++) {
                    int pin = p + kk - 1;
                    if (pin >= 0 && pin < 64) {
                        unsigned char bval = xi[pin];
                        const float *emb_row = embed + bval * E;
                        const float *w_row = conv_w + (kk * E + 0) * CO + oc; // stride CO for ic
                        for (int ic = 0; ic < E; ic++) {
                            acc += emb_row[ic] * w_row[ic * CO];
                        }
                    }
                }
                h[p * CO + oc] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // Global average pool
        for (int oc = 0; oc < CO; oc++) {
            float sum = 0.0f;
            for (int p = 0; p < 64; p++) sum += h[p * CO + oc];
            pooled[oc] = sum / 64.0f;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int oc = 0; oc < CO; oc++) {
                acc += pooled[oc] * fc_w[oc * C + c];
            }
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h); free(pooled); free(logits);
    return 0;
}
```