```hypothesis
Family: label-conv1d. A shallow 1D CNN (8 filters, kernel 5, global average pooling, linear) captures local temporal patterns (spikes, level shifts, frequency changes) that per-position linear models miss. The 64-sample quantized sinusoids have strong local structure; a small receptive field suffices. If dev accuracy does not exceed label-linear by >0.5%, the added complexity is not justified.
```
```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (fixed, no tuning on test)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
OUT_CH = 8          # number of conv filters
KERNEL = 5          # kernel size (odd)
PAD = KERNEL // 2   # same padding
IN_CH = 1
C = 2               # classes
D = 64              # input length (from card)

rng = np.random.default_rng(SEED)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    global D, C
    D = card["input"]["bytes"]
    C = card["classes"]
    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    # Per-position normalization (float32)
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std  # (n, D)
    # Reshape for conv: (n, 1, D)
    X_conv = X_norm[:, None, :]

    # Initialize weights
    # conv_weight: (OUT_CH, IN_CH, KERNEL)
    conv_w = (rng.uniform(-1, 1, (OUT_CH, IN_CH, KERNEL)) * math.sqrt(6.0 / (IN_CH * KERNEL))).astype(np.float32)
    conv_b = np.zeros(OUT_CH, dtype=np.float32)
    # linear_weight: (OUT_CH, C)
    lin_w = (rng.uniform(-1, 1, (OUT_CH, C)) * math.sqrt(6.0 / OUT_CH)).astype(np.float32)
    lin_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x):  # x: (B, 1, D)
        B = x.shape[0]
        # conv1d with same padding
        out = np.zeros((B, OUT_CH, D), dtype=np.float32)
        for oc in range(OUT_CH):
            for ic in range(IN_CH):
                w = conv_w[oc, ic]  # (KERNEL,)
                b = conv_b[oc]
                # naive convolution
                for i in range(D):
                    s = 0.0
                    for k in range(KERNEL):
                        idx = i - PAD + k
                        if 0 <= idx < D:
                            s += x[:, ic, idx] * w[k]
                    out[:, oc, i] += s
                out[:, oc, :] += b
        # ReLU
        out = np.maximum(out, 0)
        # Global average pooling
        gap = out.mean(axis=2)  # (B, OUT_CH)
        # Linear
        logits = gap @ lin_w + lin_b  # (B, C)
        return logits, out, gap

    def softmax_grad(logits, y_idx):
        # logits: (B, C)
        max_log = logits.max(axis=1, keepdims=True)
        exp = np.exp(logits - max_log)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return probs / len(y_idx)  # (B, C)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_conv[idx]
            yb = y[idx]
            logits, conv_out, gap = forward(xb)
            grad_logits = softmax_grad(logits, yb)  # (B, C)
            # Linear gradients
            grad_lin_w = gap.T @ grad_logits  # (OUT_CH, C)
            grad_lin_b = grad_logits.sum(axis=0)  # (C,)
            # Gap gradients
            grad_gap = grad_logits @ lin_w.T  # (B, OUT_CH)
            # Conv out gradients (after ReLU)
            grad_conv_out = grad_gap[:, :, None] / D  # (B, OUT_CH, 1) broadcast to (B, OUT_CH, D)
            grad_conv_out = grad_conv_out * (conv_out > 0)  # ReLU derivative
            # Conv weight and bias gradients
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for oc in range(OUT_CH):
                for ic in range(IN_CH):
                    for k in range(KERNEL):
                        # input index offset
                        # grad_conv_w[oc, ic, k] = sum_b sum_i grad_conv_out[b, oc, i] * xb[b, ic, i - PAD + k]
                        total = 0.0
                        for b in range(xb.shape[0]):
                            for i in range(D):
                                idx_in = i - PAD + k
                                if 0 <= idx_in < D:
                                    total += grad_conv_out[b, oc, i] * xb[b, ic, idx_in]
                        grad_conv_w[oc, ic, k] = total
                grad_conv_b[oc] = grad_conv_out[:, oc, :].sum()
            # Add L2
            grad_conv_w += L2 * conv_w
            grad_lin_w += L2 * lin_w
            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic: 0x434E5631 ("CNV1")
    # int32: D, C, OUT_CH, KERNEL
    # float32: mean[D], std[D]
    # float32: conv_w[OUT_CH][IN_CH][KERNEL] (IN_CH=1)
    # float32: conv_b[OUT_CH]
    # float32: lin_w[OUT_CH][C]
    # float32: lin_b[C]
    magic = 0x434E5631
    header = struct.pack("<5i", magic, D, C, OUT_CH, KERNEL)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        lin_w.astype("<f4").tobytes() +
        lin_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int D = hd[1], C = hd[2], OUT_CH = hd[3], KERNEL = hd[4];
    int PAD = KERNEL / 2;
    if (C < 1 || C > 256 || D <= 0 || OUT_CH <= 0 || KERNEL <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    // Expected weight size: header(20) + mean[D] + std[D] + conv_w[OUT_CH*KERNEL] + conv_b[OUT_CH] + lin_w[OUT_CH*C] + lin_b[C]
    long expected = 20 + 4L * (2*D + OUT_CH*KERNEL + OUT_CH + OUT_CH*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5); // after 5 int32
    const float *mean = ptr; ptr += D;
    const float *std = ptr; ptr += D;
    const float *conv_w = ptr; ptr += (long)OUT_CH * KERNEL;
    const float *conv_b = ptr; ptr += OUT_CH;
    const float *lin_w = ptr; ptr += (long)OUT_CH * C;
    const float *lin_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * OUT_CH * D);
    float *gap = malloc(sizeof(float) * OUT_CH);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }

        // Normalize and compute conv1d with same padding
        for (int oc = 0; oc < OUT_CH; oc++) {
            for (int t = 0; t < D; t++) {
                float sum = conv_b[oc];
                for (int kk = 0; kk < KERNEL; kk++) {
                    int idx = t - PAD + kk;
                    if (idx >= 0 && idx < D) {
                        float val = (xi[idx] - mean[idx]) / std[idx];
                        sum += val * conv_w[oc * KERNEL + kk];
                    }
                }
                conv_out[oc * D + t] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }
        // Global average pooling
        for (int oc = 0; oc < OUT_CH; oc++) {
            float s = 0.0f;
            for (int t = 0; t < D; t++) s += conv_out[oc * D + t];
            gap[oc] = s / D;
        }
        // Linear
        for (int c = 0; c < C; c++) {
            float s = lin_b[c];
            for (int oc = 0; oc < OUT_CH; oc++) s += gap[oc] * lin_w[oc * C + c];
            logits[c] = s;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```