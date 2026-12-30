```hypothesis
Family: label-cnn1d (tiny 1D CNN with per-position standardization, 8 filters × kernel-5, global max-pool, linear head).
Why: Anomalies are local temporal patterns (spikes, step shifts, frequency changes) that independent per-byte features miss; a small shared-kernel CNN detects them with strong weight sharing. The model is ~2K parameters, fits in L1, and runs ~3k integer MACs/item.
Failure signal: Dev accuracy ≤ label-linear (≈90%) or inference > 50k cycles/item.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score → Conv1d(8 filters, kernel=5, pad=2) → ReLU → GlobalMaxPool → Linear(2).
Deterministic (seed=1), Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights exported as int8 with per-tensor scales for fast integer inference."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FILTERS, KERNEL = 8, 5
PAD = KERNEL // 2
MAGIC = 0x434E4E31  # 'CNN1' little-endian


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
    n, d = X.shape
    assert d == 64 and C == 2 and KERNEL == 5 and N_FILTERS == 8

    rng = np.random.default_rng(SEED)

    # Per-position standardization (float32)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)  # (n, 64)

    # Parameters: conv_w [8,5], conv_b [8], fc_w [8,2], fc_b [2]
    conv_w = (rng.uniform(-1, 1, (N_FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    conv_b = np.zeros(N_FILTERS, np.float32)
    fc_w = (rng.uniform(-1, 1, (N_FILTERS, C)) * math.sqrt(6.0 / N_FILTERS)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        # x: (B, 64)
        B = x.shape[0]
        # Conv1d with padding=2
        xp = np.pad(x, ((0, 0), (PAD, PAD)), mode='constant')  # (B, 68)
        conv_out = np.zeros((B, d, N_FILTERS), np.float32)
        for f in range(N_FILTERS):
            for k in range(KERNEL):
                conv_out[:, :, f] += xp[:, k:k+d] * conv_w[f, k]
            conv_out[:, :, f] += conv_b[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global max pool over time
        pooled = conv_out.max(axis=1)  # (B, 8)
        # Linear
        logits = pooled @ fc_w + fc_b
        return logits, pooled, conv_out

    def backward(logits, pooled, conv_out, y_batch, x_batch):
        B = y_batch.shape[0]
        # Softmax + CE gradient
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        grad_logits = probs / B  # (B, 2)

        # fc_w, fc_b grads
        grad_fc_w = pooled.T @ grad_logits + L2 * fc_w
        grad_fc_b = grad_logits.sum(axis=0)

        # Backprop through max pool
        grad_pooled = grad_logits @ fc_w.T  # (B, 8)
        grad_conv_out = np.zeros_like(conv_out)
        # Max pool gradient: only max positions get gradient
        for b in range(B):
            for f in range(N_FILTERS):
                max_pos = np.argmax(conv_out[b, :, f])
                grad_conv_out[b, max_pos, f] = grad_pooled[b, f]

        # ReLU gradient
        grad_conv_out[conv_out <= 0] = 0

        # Conv gradients
        xp = np.pad(x_batch, ((0, 0), (PAD, PAD)), mode='constant')
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = np.zeros_like(conv_b)
        for f in range(N_FILTERS):
            for k in range(KERNEL):
                grad_conv_w[f, k] = (grad_conv_out[:, :, f] * xp[:, k:k+d]).sum() + L2 * conv_w[f, k]
            grad_conv_b[f] = grad_conv_out[:, :, f].sum()

        return [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, pooled, conv_out = forward(xb)
            grads = backward(logits, pooled, conv_out, yb, xb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Quantize weights to int8 with per-tensor scales
    def quantize(w):
        scale = np.abs(w).max() / 127.0
        if scale == 0:
            scale = 1.0
        w_q = np.clip(np.round(w / scale), -128, 127).astype(np.int8)
        return w_q, np.float32(scale)

    conv_w_q, conv_w_s = quantize(conv_w)
    conv_b_q, conv_b_s = quantize(conv_b)
    fc_w_q, fc_w_s = quantize(fc_w)
    fc_b_q, fc_b_s = quantize(fc_b)

    # Also quantize mu, sd for input standardization
    mu_q, mu_s = quantize(mu)
    sd_q, sd_s = quantize(sd)

    # Pack weights: magic, d, n_filters, kernel, C, then quantized arrays + scales
    # Order: mu_q[64], mu_s, sd_q[64], sd_s,
    #        conv_w_q[8,5], conv_w_s, conv_b_q[8], conv_b_s,
    #        fc_w_q[8,2], fc_w_s, fc_b_q[2], fc_b_s
    out = struct.pack("<5i", MAGIC, d, N_FILTERS, KERNEL, C)
    out += mu_q.tobytes() + struct.pack("<f", mu_s)
    out += sd_q.tobytes() + struct.pack("<f", sd_s)
    out += conv_w_q.tobytes() + struct.pack("<f", conv_w_s)
    out += conv_b_q.tobytes() + struct.pack("<f", conv_b_s)
    out += fc_w_q.tobytes() + struct.pack("<f", fc_w_s)
    out += fc_b_q.tobytes() + struct.pack("<f", fc_b_s)

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * 1D CNN with int8 weights, per-tensor scales. Input: 64 bytes per record. Output: 1 byte class. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hdr = (int32_t*)wb;
    if (nw < 20 || hdr[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hdr[1], NF = hdr[2], K = hdr[3], C = hdr[4];
    if (d != 64 || NF != 8 || K != 5 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }

    const unsigned char *p = wb + 20;
    int8_t mu_q[64]; float mu_s; memcpy(mu_q, p, 64); p+=64; memcpy(&mu_s, p, 4); p+=4;
    int8_t sd_q[64]; float sd_s; memcpy(sd_q, p, 64); p+=64; memcpy(&sd_s, p, 4); p+=4;
    int8_t cw_q[8][5]; float cw_s; memcpy(cw_q, p, 40); p+=40; memcpy(&cw_s, p, 4); p+=4;
    int8_t cb_q[8]; float cb_s; memcpy(cb_q, p, 8); p+=8; memcpy(&cb_s, p, 4); p+=4;
    int8_t fw_q[8][2]; float fw_s; memcpy(fw_q, p, 16); p+=16; memcpy(&fw_s, p, 4); p+=4;
    int8_t fb_q[2]; float fb_s; memcpy(fb_q, p, 2); p+=2; memcpy(&fb_s, p, 4); p+=4;

    // Expected weight size
    long expected = 20 + 64+4 + 64+4 + 40+4 + 8+4 + 16+4 + 2+4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float xn[64];
    float conv_out[64][8];
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Standardize: xn[j] = (xi[j] - mu) / sd  using quantized mu, sd
        for (int j = 0; j < d; j++) {
            float mu = mu_q[j] * mu_s;
            float sd = sd_q[j] * sd_s;
            xn[j] = (xi[j] - mu) / sd;
        }

        // Conv1d: 8 filters, kernel 5, pad 2 -> output 64x8
        for (int f = 0; f < NF; f++) {
            float b = cb_q[f] * cb_s;
            for (int t = 0; t < d; t++) {
                float acc = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 2; // pad=2
                    if (idx >= 0 && idx < d) {
                        acc += xn[idx] * (cw_q[f][kk] * cw_s);
                    }
                }
                conv_out[t][f] = acc > 0 ? acc : 0; // ReLU
            }
        }

        // Global max pool over time
        for (int f = 0; f < NF; f++) {
            float m = conv_out[0][f];
            for (int t = 1; t < d; t++) if (conv_out[t][f] > m) m = conv_out[t][f];
            pooled[f] = m;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float acc = fb_q[c] * fb_s;
            for (int f = 0; f < NF; f++) {
                acc += pooled[f] * (fw_q[f][c] * fw_s);
            }
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```