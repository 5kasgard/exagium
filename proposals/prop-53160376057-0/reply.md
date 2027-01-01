```hypothesis
The anomalies are local temporal patterns (spike, level shift, frequency change) that a 1D convolutional layer can detect with few filters. A tiny CNN with global average pooling should outperform linear regression on raw samples while remaining extremely fast at inference.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input (64,) -> per-position z-score -> Conv1D(8 filters, kernel=5, padding=same) -> ReLU
-> GlobalAvgPool -> Dense(2) -> softmax. Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Deterministic (seed=1), single thread. Exports weights as:
  magic(0x434E4E31), d, C, conv_out, kernel_size,
  mean[d], std[d], conv_w[conv_out*kernel_size], conv_b[conv_out], dense_w[conv_out*C], dense_b[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

CONV_OUT = 8
KERNEL_SIZE = 5
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100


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
    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd  # (n, d)

    # parameters
    # conv: (conv_out, kernel_size)
    Wc = (rng.uniform(-1, 1, (CONV_OUT, KERNEL_SIZE)) * math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    bc = np.zeros(CONV_OUT, np.float32)
    # dense: (conv_out, C)
    Wd = (rng.uniform(-1, 1, (CONV_OUT, C)) * math.sqrt(6.0 / CONV_OUT)).astype(np.float32)
    bd = np.zeros(C, np.float32)
    params = [Wc, bc, Wd, bd]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    pad = KERNEL_SIZE // 2
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (b, d)
            yy = y[idx]          # (b,)

            # forward conv with padding same
            b = x.shape[0]
            # pad x
            xp = np.pad(x, ((0, 0), (pad, pad)), mode='constant')  # (b, d+2*pad)
            h = np.zeros((b, d, CONV_OUT), np.float32)
            for c in range(CONV_OUT):
                w = Wc[c]  # (kernel_size,)
                for i in range(d):
                    h[:, i, c] = np.dot(xp[:, i:i+KERNEL_SIZE], w) + bc[c]
            h = np.maximum(h, 0)  # ReLU

            # global average pooling
            h_avg = h.mean(axis=1)  # (b, CONV_OUT)

            # dense
            logits = h_avg @ Wd + bd  # (b, C)

            # softmax cross-entropy gradient
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            g = probs / b  # (b, C)

            # gradients
            g_Wd = h_avg.T @ g + L2 * Wd
            g_bd = g.sum(axis=0)
            g_h_avg = g @ Wd.T  # (b, CONV_OUT)
            g_h = g_h_avg[:, None, :] / d  # (b, 1, CONV_OUT) broadcast over time
            g_h = g_h * (h > 0)  # ReLU gradient

            g_Wc = np.zeros_like(Wc)
            g_bc = np.zeros_like(bc)
            for c in range(CONV_OUT):
                g_bc[c] = g_h[:, :, c].sum()
                for i in range(d):
                    g_Wc[c] += np.dot(xp[:, i:i+KERNEL_SIZE].T, g_h[:, i, c])
            g_Wc += L2 * Wc

            grads = [g_Wc, g_bc, g_Wd, g_bd]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # export
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, C, CONV_OUT, KERNEL_SIZE)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += Wc.astype("<f4").tobytes()
    out += bc.astype("<f4").tobytes()
    out += Wd.astype("<f4").tobytes()
    out += bd.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], conv_out = hd[3], kernel_size = hd[4];
    if (d <= 0 || C <= 0 || C > 256 || conv_out <= 0 || kernel_size <= 0 || kernel_size > d) {
        fprintf(stderr, "bad header values\n"); return 3;
    }
    int pad = kernel_size / 2;
    // pointer after header (5 int32 = 20 bytes)
    const float *p = (const float *)(wb + 20);
    const float *mean = p; p += d;
    const float *std = p; p += d;
    const float *Wc = p; p += (long)conv_out * kernel_size;
    const float *bc = p; p += conv_out;
    const float *Wd = p; p += (long)conv_out * C;
    const float *bd = p; p += C;
    // validate total size
    long expected = 20 + (long)(d + d + conv_out * kernel_size + conv_out + conv_out * C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xp = malloc((d + 2 * pad) * sizeof(float));
    float *h = malloc(d * conv_out * sizeof(float));
    float *h_avg = malloc(conv_out * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *exp_logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize and pad
        for (int j = 0; j < d; j++) {
            xp[pad + j] = (xi[j] - mean[j]) / std[j];
        }
        for (int j = 0; j < pad; j++) {
            xp[j] = 0.0f;
            xp[pad + d + j] = 0.0f;
        }

        // convolution
        for (int c = 0; c < conv_out; c++) {
            const float *wc = Wc + c * kernel_size;
            float bias = bc[c];
            for (int j = 0; j < d; j++) {
                float sum = bias;
                for (int kk = 0; kk < kernel_size; kk++) {
                    sum += xp[j + kk] * wc[kk];
                }
                h[j * conv_out + c] = sum > 0 ? sum : 0.0f; // ReLU
            }
        }

        // global average pooling
        for (int c = 0; c < conv_out; c++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += h[j * conv_out + c];
            h_avg[c] = sum / d;
        }

        // dense
        for (int c = 0; c < C; c++) {
            float sum = bd[c];
            for (int u = 0; u < conv_out; u++) sum += h_avg[u] * Wd[u * C + c];
            logits[c] = sum;
        }

        // argmax (softmax not needed for argmax)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```