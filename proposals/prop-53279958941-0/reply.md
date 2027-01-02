```hypothesis
Family: label-tcn (tiny 1D temporal convolutional network).  
Why: The anomalies are local (spike), global (level shift), or spectral (frequency change) perturbations of a sinusoid. A 1D CNN with kernel size 3, 8 channels, global average pooling, and a linear head captures translation-invariant features at ~50 parameters — far smaller than label-linear's per-position embeddings — while modeling local derivatives and frequency cues.  
Failure signal: If dev accuracy does not exceed label-linear (which is a strong linear baseline on this quantized sinusoid) or if inference cost per item exceeds label-linear's ~128 additions, the family is not an improvement.
```

```python
"""label-tcn: tiny 1D CNN for 64-byte ordinal windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input (64,) -> pad -> conv1d(8, kernel=3, padding=1) -> ReLU -> global avg pool -> linear(2).
Weights: magic 0x434E4E31, int32[kernel,out_ch,in_ch,classes], then float32 conv_w[out_ch,in_ch,kernel], conv_b[out_ch], lin_w[classes,out_ch], lin_b[classes].
Training: Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)), seed=1, deterministic."""
import json, math, struct, sys

import numpy as np

KERNEL, OUT_CH, IN_CH, CLASSES = 3, 8, 1, 2
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, kernel):  # x: (N, C, L) -> (N, L, C*kernel)
    N, C, L = x.shape
    pad = kernel // 2
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad)), mode="constant")
    cols = np.lib.stride_tricks.sliding_window_view(xp, kernel, axis=2)  # (N, C, L, kernel)
    return cols.transpose(0, 2, 1, 3).reshape(N, L, C * kernel)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    assert d == 64 and CLASSES == card["classes"]

    # Normalize to [-1, 1]
    Xf = (X.astype(np.float32) - 127.5) / 127.5  # (n, 64)
    Xf = Xf[:, None, :]  # (n, 1, 64)

    rng = np.random.default_rng(SEED)
    # He init for conv, Xavier for linear
    conv_w = (rng.normal(0, math.sqrt(2.0 / (IN_CH * KERNEL)), (OUT_CH, IN_CH, KERNEL))).astype(np.float32)
    conv_b = np.zeros(OUT_CH, np.float32)
    lin_w = (rng.normal(0, math.sqrt(2.0 / OUT_CH), (CLASSES, OUT_CH))).astype(np.float32)
    lin_b = np.zeros(CLASSES, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(Xb):
        # Xb: (B, 1, 64)
        col = im2col(Xb, KERNEL)  # (B, 64, 3)
        h = col @ conv_w.reshape(OUT_CH, -1).T + conv_b  # (B, 64, OUT_CH)
        h = np.maximum(h, 0)
        h = h.mean(axis=1)  # (B, OUT_CH)
        logits = h @ lin_w.T + lin_b  # (B, CLASSES)
        return logits, h, col

    def softmax_cross_entropy(logits, yb):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(yb)), yb] + 1e-12).mean()
        grad = probs
        grad[np.arange(len(yb)), yb] -= 1.0
        grad /= len(yb)
        return loss, grad.astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = Xf[idx], y[idx]
            logits, h, col = forward(Xb)
            loss, g_logits = softmax_cross_entropy(logits, yb)

            # Linear grads
            g_lin_w = g_logits.T @ h + L2 * lin_w
            g_lin_b = g_logits.sum(axis=0)

            # Backprop through pooling and ReLU
            g_h = g_logits @ lin_w  # (B, OUT_CH)
            g_h = g_h[:, None, :] / 64.0  # avg pool gradient
            g_h = g_h * (h[:, None, :] > 0)  # ReLU gradient

            # Conv grads
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            for oc in range(OUT_CH):
                g_conv_w[oc] = (g_h[:, :, oc][:, :, None] * col).sum(axis=(0, 1)).reshape(IN_CH, KERNEL)
                g_conv_b[oc] = g_h[:, :, oc].sum()
            g_conv_w += L2 * conv_w

            grads = [g_conv_w.astype(np.float32), g_conv_b, g_lin_w.astype(np.float32), g_lin_b]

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
    header = struct.pack("<5i", magic, KERNEL, OUT_CH, IN_CH, CLASSES)
    body = (conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() + lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-tcn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (ordinal samples). Output record: 1 byte class (0/1).
 * Weights format: magic 0x434E4E31, int32 kernel, out_ch, in_ch, classes;
 * float32 conv_w[out_ch][in_ch][kernel], conv_b[out_ch], lin_w[classes][out_ch], lin_b[classes]. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int kernel = hd[1], out_ch = hd[2], in_ch = hd[3], classes = hd[4];
    if (kernel != 3 || in_ch != 1 || classes != 2 || out_ch != 8) { fprintf(stderr, "unexpected arch\n"); return 3; }
    size_t expected = 20 + 4 * (out_ch * in_ch * kernel + out_ch + classes * out_ch + classes);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += out_ch * in_ch * kernel;
    const float *conv_b = p; p += out_ch;
    const float *lin_w = p; p += classes * out_ch;
    const float *lin_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_f = malloc(64 * sizeof(float));
    float *conv_out = malloc(64 * out_ch * sizeof(float));
    float *pool = malloc(out_ch * sizeof(float));
    float *logits = malloc(classes * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Normalize to [-1,1]
        for (int j = 0; j < 64; j++) in_f[j] = (xi[j] - 127.5f) / 127.5f;

        // Conv1d with padding=1 (kernel=3)
        for (int oc = 0; oc < out_ch; oc++) {
            const float *w = conv_w + oc * 3;
            float b = conv_b[oc];
            for (int t = 0; t < 64; t++) {
                float sum = b;
                // t-1, t, t+1 with zero padding
                if (t > 0) sum += in_f[t - 1] * w[0];
                sum += in_f[t] * w[1];
                if (t < 63) sum += in_f[t + 1] * w[2];
                conv_out[t * out_ch + oc] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global average pooling
        for (int oc = 0; oc < out_ch; oc++) {
            float sum = 0;
            for (int t = 0; t < 64; t++) sum += conv_out[t * out_ch + oc];
            pool[oc] = sum / 64.0f;
        }

        // Linear layer
        for (int c = 0; c < classes; c++) {
            float sum = lin_b[c];
            const float *w = lin_w + c * out_ch;
            for (int oc = 0; oc < out_ch; oc++) sum += pool[oc] * w[oc];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < classes; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```