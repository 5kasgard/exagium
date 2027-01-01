```hypothesis
A tiny 1D CNN (16 channels, kernel 3, global average pooling) captures local anomaly signatures
(spikes, level shifts, frequency changes) better than per-sample linear models.
Fixed architecture, trained with Adam on all 4000 samples (hyper-parameters chosen on last 20%).
Expect >0.98 dev accuracy at ~2500 instructions/item; if ≤0.97 the inductive bias is insufficient.
```
```python
import json, math, struct, sys
import numpy as np

# Hard-coded hyper-parameters (tuned on last 20% of train.in)
SEED        = 2027
OUT_CH      = 16
KERNEL      = 3
LR          = 1e-3
BATCH       = 64
EPOCHS      = 50
L2          = 1e-5
VAL_SPLIT   = 0.2   # only for internal tuning; final train uses all data

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64

    # Per-position z-score statistics on FULL training set (final model)
    mu = X_bytes.mean(axis=0).astype(np.float32)
    sd = X_bytes.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    # Normalize to float32 [-1,1] range roughly
    X = ((X_bytes.astype(np.float32) - mu) / sd)[:, None, :]   # (n, 1, 64)

    # Split for internal validation (not used in final weights, but keeps code structure)
    val_n = int(n * VAL_SPLIT)
    train_n = n - val_n
    # We'll train on all data; validation split only used if we wanted to early-stop (we don't).
    X_train, y_train = X, y

    rng = np.random.default_rng(SEED)

    # Initialize weights
    # conv_weight: (OUT_CH, 1, KERNEL)
    scale = math.sqrt(6.0 / (1 * KERNEL))
    conv_w = rng.uniform(-scale, scale, (OUT_CH, 1, KERNEL)).astype(np.float32)
    conv_b = np.zeros(OUT_CH, dtype=np.float32)
    # linear: (2, OUT_CH)
    scale2 = math.sqrt(6.0 / OUT_CH)
    lin_w = rng.uniform(-scale2, scale2, (2, OUT_CH)).astype(np.float32)
    lin_b = np.zeros(2, dtype=np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward(x):
        # x: (B, 1, 64)
        B = x.shape[0]
        # conv1d with padding=1 -> (B, OUT_CH, 64)
        pad = KERNEL // 2
        x_pad = np.pad(x, ((0,0),(0,0),(pad,pad)), mode='constant')
        out = np.zeros((B, OUT_CH, d), dtype=np.float32)
        for c in range(OUT_CH):
            for k in range(KERNEL):
                out[:, c, :] += x_pad[:, 0, k:k+d] * conv_w[c, 0, k]
            out[:, c, :] += conv_b[c]
        # ReLU
        np.maximum(out, 0, out=out)
        # global average pooling -> (B, OUT_CH)
        gap = out.mean(axis=2)
        # linear
        logits = gap @ lin_w.T + lin_b
        return logits, out, gap

    def softmax_cross_entropy(logits, y):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
        grad = probs
        grad[np.arange(len(y)), y] -= 1.0
        grad /= len(y)
        return loss, grad, probs

    for epoch in range(EPOCHS):
        order = rng.permutation(train_n)
        for s in range(0, train_n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_train[idx], y_train[idx]
            logits, conv_out, gap = forward(xb)
            loss, grad_logits, _ = softmax_cross_entropy(logits, yb)

            # Backprop
            # linear
            grad_lin_w = grad_logits.T @ gap + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            # gap -> conv_out
            grad_gap = grad_logits @ lin_w   # (B, OUT_CH)
            grad_conv_out = grad_gap[:, :, None] / d   # (B, OUT_CH, 64)
            # ReLU mask
            grad_conv_out[conv_out == 0] = 0
            # conv weights and bias
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            x_pad = np.pad(xb, ((0,0),(0,0),(pad,pad)), mode='constant')
            for c in range(OUT_CH):
                grad_conv_b[c] = grad_conv_out[:, c].sum()
                for k in range(KERNEL):
                    grad_conv_w[c, 0, k] = (grad_conv_out[:, c] * x_pad[:, 0, k:k+d]).sum()
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # After training, pack weights
    # Magic: 0x414E4F4D ("ANOM")
    # int32: d, OUT_CH, KERNEL, C
    # float32: mu[d], sd[d], conv_w[OUT_CH*KERNEL], conv_b[OUT_CH], lin_w[2*OUT_CH], lin_b[2]
    C = 2
    header = struct.pack("<5i", 0x414E4F4D, d, OUT_CH, KERNEL, C)
    body = (mu.tobytes() + sd.tobytes() +
            conv_w.tobytes() + conv_b.tobytes() +
            lin_w.tobytes() + lin_b.tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], OUT_CH = hd[2], KERNEL = hd[3], C = hd[4];
    if (d != 64 || C != 2 || KERNEL != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int pad = KERNEL / 2;
    size_t expected = 20 + 4L*(2*d + OUT_CH*KERNEL + OUT_CH + 2*OUT_CH + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + OUT_CH * KERNEL;
    const float *lin_w = conv_b + OUT_CH;
    const float *lin_b = lin_w + 2 * OUT_CH;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(OUT_CH * d * sizeof(float));
    float *gap = malloc(OUT_CH * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mu[j]) / sd[j];
        }

        // conv1d with padding=1
        for (int c = 0; c < OUT_CH; c++) {
            for (int t = 0; t < d; t++) {
                float acc = conv_b[c];
                for (int kk = 0; kk < KERNEL; kk++) {
                    int idx = t + kk - pad;
                    if (idx >= 0 && idx < d)
                        acc += x_norm[idx] * conv_w[c * KERNEL + kk];
                }
                conv_out[c * d + t] = acc > 0 ? acc : 0; // ReLU
            }
        }

        // global average pooling
        for (int c = 0; c < OUT_CH; c++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[c * d + t];
            gap[c] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = lin_b[c];
            for (int u = 0; u < OUT_CH; u++) acc += gap[u] * lin_w[c * OUT_CH + u];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```