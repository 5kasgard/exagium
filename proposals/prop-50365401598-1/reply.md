```hypothesis
Family: label-cnn1d (1D convolution + global max pooling + linear). The anomalies are local patterns (spikes, level shifts, frequency changes) in a 1D sinusoidal signal. A tiny CNN with 8 filters of width 3 captures these translation-invariantly with only ~50 parameters, beating linear models on accuracy while adding negligible CPU cost (≈1.5k FLOPs/item). Failure: dev accuracy ≤ label-linear or instructions/item > 2× label-linear.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

NUM_FILTERS = 8
KERNEL_SIZE = 3
INPUT_LEN = 64
CLASSES = 2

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
    assert d == INPUT_LEN
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0

    rng = np.random.default_rng(SEED)
    conv_W = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE)) * math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    lin_W = (rng.uniform(-1, 1, (NUM_FILTERS, CLASSES)) * math.sqrt(6.0 / NUM_FILTERS)).astype(np.float32)
    lin_b = np.zeros(CLASSES, np.float32)

    params = [conv_W, conv_b, lin_W, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(X_batch):
        B = X_batch.shape[0]
        X_pad = np.pad(X_batch, ((0,0),(1,1)), mode='constant')
        conv_out = np.zeros((B, INPUT_LEN, NUM_FILTERS), dtype=np.float32)
        for f in range(NUM_FILTERS):
            w = conv_W[f]
            for t in range(INPUT_LEN):
                conv_out[:, t, f] = (X_pad[:, t] * w[0] + X_pad[:, t+1] * w[1] + X_pad[:, t+2] * w[2]) + conv_b[f]
        relu_out = np.maximum(conv_out, 0)
        pooled = np.max(relu_out, axis=1)
        logits = pooled @ lin_W + lin_b
        return logits, (X_batch, X_pad, conv_out, relu_out, pooled)

    def backward(grad_logits, cache):
        X_batch, X_pad, conv_out, relu_out, pooled = cache
        B = X_batch.shape[0]
        grad_lin_W = pooled.T @ grad_logits
        grad_lin_b = grad_logits.sum(axis=0)
        grad_pooled = grad_logits @ lin_W.T
        max_indices = np.argmax(relu_out, axis=1)
        grad_relu = np.zeros_like(relu_out)
        for b in range(B):
            for f in range(NUM_FILTERS):
                grad_relu[b, max_indices[b, f], f] = grad_pooled[b, f]
        grad_conv = grad_relu * (conv_out > 0)
        grad_conv_W = np.zeros_like(conv_W)
        grad_conv_b = np.zeros_like(conv_b)
        for f in range(NUM_FILTERS):
            grad_conv_b[f] = grad_conv[:, :, f].sum()
            for t in range(INPUT_LEN):
                grad_conv_W[f, 0] += np.sum(grad_conv[:, t, f] * X_pad[:, t])
                grad_conv_W[f, 1] += np.sum(grad_conv[:, t, f] * X_pad[:, t+1])
                grad_conv_W[f, 2] += np.sum(grad_conv[:, t, f] * X_pad[:, t+2])
        grad_conv_W += L2 * conv_W
        grad_lin_W += L2 * lin_W
        return [grad_conv_W, grad_conv_b, grad_lin_W, grad_lin_b]

    def softmax_cross_entropy_grad(logits, y_batch):
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_batch)), y_batch] -= 1.0
        return probs / len(y_batch)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            X_batch = X[idx]
            y_batch = y[idx]
            logits, cache = forward(X_batch)
            grad_logits = softmax_cross_entropy_grad(logits, y_batch)
            grads = backward(grad_logits, cache)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    magic = 0x434E4E31
    out = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, CLASSES)
    out += conv_W.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_W.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    int d = hd[1], num_filters = hd[2], kernel_size = hd[3], C = hd[4];
    if (d != 64 || kernel_size != 3 || num_filters != 8 || C != 2) {
        fprintf(stderr, "unexpected architecture parameters\n"); return 3; }
    long expected = 20
        + (long)num_filters * kernel_size * 4
        + (long)num_filters * 4
        + (long)num_filters * C * 4
        + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *conv_W = (const float *)(hd + 5);
    const float *conv_b = conv_W + (long)num_filters * kernel_size;
    const float *lin_W = conv_b + num_filters;
    const float *lin_b = lin_W + (long)num_filters * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float input[64], pooled[8], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < 64; j++) input[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        for (int f = 0; f < num_filters; f++) {
            const float *w = conv_W + f * kernel_size;
            float b = conv_b[f];
            float max_val = -1e30f;
            for (int t = 0; t < 64; t++) {
                float sum = b;
                if (t-1 >= 0) sum += input[t-1] * w[0];
                sum += input[t] * w[1];
                if (t+1 < 64) sum += input[t+1] * w[2];
                float relu = sum > 0.0f ? sum : 0.0f;
                if (relu > max_val) max_val = relu;
            }
            pooled[f] = max_val;
        }
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < num_filters; f++) sum += pooled[f] * lin_W[f * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```