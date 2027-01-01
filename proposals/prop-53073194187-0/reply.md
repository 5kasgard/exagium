```hypothesis
Family: anocnn (1D CNN for anomaly detection). The task involves temporal patterns in 64-sample windows; a small 1D CNN with shared weights can capture local anomaly signatures (spikes, shifts, frequency changes) better than per-position linear models. We use per-position input normalization, a single conv layer (16 filters, kernel 3), global average pooling, and a linear classifier. This should exceed label-linear accuracy (0.9695) with modest inference cost (~2k instructions/item). Failure would be if dev accuracy <= 0.97 or cost > 10k.
```

```python
"""anocnn: 1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position z-scoring -> Conv1d(1->16, k=3, pad=same) -> ReLU -> GlobalAvgPool -> Linear(16->2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic 0x414E4F43, d=64, k=3, F=16, C=2; then float32 arrays:
mean[64], std[64], conv_w[16*3], conv_b[16], fc_w[16*2], fc_b[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
KERNEL_SIZE, NUM_FILTERS = 3, 16


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-position normalization
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = ((Xf - mean) / std).astype(np.float32)  # (n, 64)

    rng = np.random.default_rng(SEED)
    # He init for conv (fan_in = kernel_size)
    conv_w = (rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), (NUM_FILTERS, KERNEL_SIZE))).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    # He init for fc (fan_in = NUM_FILTERS)
    fc_w = (rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B, 64)
            yy = y[idx]          # (B,)
            B = x.shape[0]

            # forward
            # pad: (B, 66)
            padded = np.pad(x, ((0, 0), (1, 1)), mode='constant')
            # conv_out: (B, 64, F)
            conv_out = np.zeros((B, 64, NUM_FILTERS), np.float32)
            for f in range(NUM_FILTERS):
                w = conv_w[f]
                conv_out[:, :, f] = (w[0] * padded[:, 0:64] +
                                     w[1] * padded[:, 1:65] +
                                     w[2] * padded[:, 2:66])
            conv_out += conv_b
            relu_out = np.maximum(conv_out, 0)
            pooled = relu_out.mean(axis=1)                 # (B, F)
            logits = pooled @ fc_w + fc_b                  # (B, 2)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dlogits = probs / B                            # (B, 2)

            # gradients
            dfc_w = pooled.T @ dlogits + L2 * fc_w         # (F, 2)
            dfc_b = dlogits.sum(axis=0)                    # (2,)
            dpooled = dlogits @ fc_w.T                     # (B, F)
            drelu = dpooled[:, None, :] / 64.0             # (B, 1, F)
            dconv = drelu * (conv_out > 0)                 # (B, 64, F)

            dconv_w = np.zeros_like(conv_w)
            dconv_b = np.zeros_like(conv_b)
            for f in range(NUM_FILTERS):
                df = dconv[:, :, f]                        # (B, 64)
                dconv_b[f] = df.sum()
                dconv_w[f, 0] = (df * padded[:, 0:64]).sum()
                dconv_w[f, 1] = (df * padded[:, 1:65]).sum()
                dconv_w[f, 2] = (df * padded[:, 2:66]).sum()
            dconv_w += L2 * conv_w

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x414E4F43  # "ANOC"
    header = struct.pack("<5i", magic, d, KERNEL_SIZE, NUM_FILTERS, C)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* anocnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x414E4F43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 3 || F != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (64 + 64 + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + 64;
    const float *conv_w = std + 64;
    const float *conv_b = conv_w + F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float padded[66];
    float conv_out[16][64];
    float pooled[16];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            padded[j+1] = (xi[j] - mean[j]) / std[j];
        }
        padded[0] = 0.0f; padded[d+1] = 0.0f;

        // conv + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                sum += w[0] * padded[t];
                sum += w[1] * padded[t+1];
                sum += w[2] * padded[t+2];
                conv_out[f][t] = fmaxf(sum, 0.0f);
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float s = 0.0f;
            for (int t = 0; t < d; t++) s += conv_out[f][t];
            pooled[f] = s / d;
        }

        // fully connected
        for (int c = 0; c < C; c++) logits[c] = fc_b[c];
        for (int f = 0; f < F; f++) {
            float pf = pooled[f];
            for (int c = 0; c < C; c++) logits[c] += pf * fc_w[f * C + c];
        }

        // argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```