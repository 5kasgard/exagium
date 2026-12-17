```hypothesis
Family: label-cnn1d – a tiny 1D CNN (8 filters, kernel 5, ReLU, global average pooling, linear) on decoded float signals.
Why: The anomalies (spikes, level shifts, frequency changes) are local temporal patterns; a small convolutional layer can detect them better than a linear model on raw bytes, while adding only ~2.5k multiply‑adds per sample.
Failure signal: If dev accuracy does not exceed label‑linear by at least 1 % (absolute), the extra complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN for anomaly detection on decoded float signals.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Architecture: 8 filters, kernel 5, padding 2, ReLU, global average pooling, linear to 2 classes.
Weights exported as: magic(0x434E4E31), d, C, nf, ks; then conv_w[nf,ks], conv_b[nf], fc_w[nf,C], fc_b[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 30
N_FILTERS = 8
KERNEL_SIZE = 5
PADDING = 2  # (KERNEL_SIZE-1)//2
L2 = 1e-5
ADAM_BETA1, ADAM_BETA2, ADAM_EPS = 0.9, 0.999, 1e-8

MAGIC = 0x434E4E31  # "CNN1" in LE


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sliding_window_view(x, window_shape, axis=1):
    """numpy.lib.stride_tricks.sliding_window_view compatible (numpy>=1.20)."""
    return np.lib.stride_tricks.sliding_window_view(x, window_shape, axis=axis)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Decode bytes to original float range [-4, 4]
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0  # (n, 64)

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # conv_w: (nf, ks)
    conv_w = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), size=(N_FILTERS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(N_FILTERS, dtype=np.float32)
    # fc_w: (nf, C)
    fc_w = rng.normal(0, math.sqrt(2.0 / N_FILTERS), size=(N_FILTERS, C)).astype(np.float32)
    fc_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute one-hot for labels
    y_onehot = np.eye(C, dtype=np.float32)[y]

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]          # (b, 64)
            y_batch = y_onehot[idx]   # (b, 2)
            bsz = x_batch.shape[0]

            # Forward
            # Pad: (b, 64) -> (b, 68)
            x_pad = np.pad(x_batch, ((0, 0), (PADDING, PADDING)), mode='constant')
            # Windows: (b, 64, 5)
            windows = sliding_window_view(x_pad, KERNEL_SIZE, axis=1)
            # Conv: (b, 64, nf)
            conv_out = np.einsum('btk,fk->btf', windows, conv_w) + conv_b
            relu_out = np.maximum(conv_out, 0)
            # Global average pooling: (b, nf)
            pool_out = relu_out.mean(axis=1)
            # Linear: (b, C)
            logits = pool_out @ fc_w + fc_b
            # Softmax + cross-entropy
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Loss (not needed for gradients, but could monitor)
            # Backward
            dlogits = (probs - y_batch) / bsz  # (b, C)
            # fc gradients
            dfc_w = pool_out.T @ dlogits + L2 * fc_w  # (nf, C)
            dfc_b = dlogits.sum(axis=0)
            # Pool gradients
            dpool = dlogits @ fc_w.T  # (b, nf)
            # ReLU gradients
            drelu = dpool[:, None, :] / 64.0  # (b, 1, nf) broadcast to (b, 64, nf)
            drelu[relu_out <= 0] = 0
            # Conv gradients
            dconv_w = np.einsum('btf,btk->fk', drelu, windows) + L2 * conv_w  # (nf, ks)
            dconv_b = drelu.sum(axis=(0, 1))

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = ADAM_BETA1 * m[i] + (1 - ADAM_BETA1) * g
                v[i] = ADAM_BETA2 * v[i] + (1 - ADAM_BETA2) * (g * g)
                m_hat = m[i] / (1 - ADAM_BETA1 ** t)
                v_hat = v[i] / (1 - ADAM_BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + ADAM_EPS)

    # Write weights.bin
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<5i", MAGIC, d, C, N_FILTERS, KERNEL_SIZE))
        f.write(conv_w.astype("<f4").tobytes())
        f.write(conv_b.astype("<f4").tobytes())
        f.write(fc_w.astype("<f4").tobytes())
        f.write(fc_b.astype("<f4").tobytes())


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (quantized samples). Output record: 1 byte (class 0/1).
 * Weights format: magic(0x434E4E31), d, C, nf, ks (int32 LE), then
 *   conv_w[nf*ks] (float32 LE), conv_b[nf], fc_w[nf*C], fc_b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned char *slurp(const char *path, long *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(3); }
    fseek(f, 0, SEEK_END);
    *len = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc(*len ? *len : 1);
    if (fread(buf, 1, *len, f) != (size_t)*len) { fprintf(stderr, "short read %s\n", path); exit(3); }
    fclose(f);
    return buf;
}

static const unsigned char *next_rec(const unsigned char *buf, long total, long *pos, uint32_t *out_len) {
    if (*pos + 4 > total) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t len = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)len > total) { fprintf(stderr, "truncated input\n"); exit(3); }
    *out_len = len;
    const unsigned char *rec = buf + *pos + 4;
    *pos += 4 + len;
    return rec;
}

static void put_rec(FILE *f, const unsigned char *rec, uint32_t len) {
    unsigned char hdr[4] = {len & 255, (len>>8)&255, (len>>16)&255, (len>>24)&255};
    fwrite(hdr, 1, 4, f);
    fwrite(rec, 1, len, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long wlen, xlen = 0;
    long N = atol(argv[3]);

    /* Load weights */
    unsigned char *wbuf = slurp(argv[1], &wlen);
    int32_t *hdr = (int32_t *)wbuf;
    if (wlen < 20 || hdr[0] != MAGIC) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hdr[1], C = hdr[2], nf = hdr[3], ks = hdr[4];
    if (d != 64 || C != 2 || nf != 8 || ks != 5) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    size_t expected = 20 + (size_t)nf*ks*4 + nf*4 + nf*C*4 + C*4;
    if (wlen != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *conv_w = (const float *)(hdr + 5);
    const float *conv_b = conv_w + nf * ks;
    const float *fc_w = conv_b + nf;
    const float *fc_b = fc_w + nf * C;

    /* Load input records if N>0 */
    unsigned char *xbuf = N ? slurp(argv[2], &xlen) : NULL;
    long pos = 0;

    /* Buffers */
    float x_decoded[64];
    float conv_out[64][8];   // [time][filter]
    float pool_out[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t reclen;
        const unsigned char *rec = next_rec(xbuf, xlen, &pos, &reclen);
        if (reclen != (uint32_t)d) { fprintf(stderr, "record %ld length %u != %d\n", i, reclen, d); return 3; }

        /* Decode bytes to float: (byte/255)*8 - 4 */
        for (int t = 0; t < d; t++) {
            x_decoded[t] = (rec[t] / 255.0f) * 8.0f - 4.0f;
        }

        /* Convolution with zero padding (padding=2) */
        for (int f = 0; f < nf; f++) {
            const float *kw = conv_w + f * ks;
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int k = 0; k < ks; k++) {
                    int idx = t + k - 2;  // kernel centered at t
                    if (idx >= 0 && idx < d) sum += x_decoded[idx] * kw[k];
                }
                conv_out[t][f] = sum > 0.0f ? sum : 0.0f;  // ReLU
            }
        }

        /* Global average pooling */
        for (int f = 0; f < nf; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[t][f];
            pool_out[f] = sum / d;
        }

        /* Linear layer */
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < nf; f++) sum += pool_out[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        /* Argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```