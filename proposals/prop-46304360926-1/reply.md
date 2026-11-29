```hypothesis
Family: label-tinycnn. A tiny CNN (8 3x3 filters, ReLU, global average pooling, linear) exploits the 2D spatial structure of 8x8 digits, which label-linear ignores. It should beat label-linear's 0.9613 accuracy while keeping inference cost low (similar Ir/item). If dev accuracy ≤ 0.965, the model is not capturing enough structure or is underfitting.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
NUM_FILTERS = 8
FILTER_SIZE = 3
INPUT_H = 8
INPUT_W = 8
INPUT_C = 1
NUM_CLASSES = 10
LR = 0.01
BATCH = 64
EPOCHS = 50
L2 = 1e-4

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
    n, d = X.shape
    assert d == INPUT_H * INPUT_W * INPUT_C
    X = X.astype(np.float32) / 16.0
    X = X.reshape(n, INPUT_C, INPUT_H, INPUT_W)
    
    rng = np.random.default_rng(SEED)
    conv_W = rng.normal(0, np.sqrt(2.0 / (INPUT_C * FILTER_SIZE * FILTER_SIZE)), 
                        (NUM_FILTERS, INPUT_C, FILTER_SIZE, FILTER_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, dtype=np.float32)
    fc_W = rng.normal(0, np.sqrt(2.0 / NUM_FILTERS), (NUM_CLASSES, NUM_FILTERS)).astype(np.float32)
    fc_b = np.zeros(NUM_CLASSES, dtype=np.float32)
    
    params = [conv_W, conv_b, fc_W, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            bsz = len(idx)
            
            x_pad = np.pad(x_batch, ((0,0),(0,0),(1,1),(1,1)), mode='constant')
            out_conv = np.zeros((bsz, NUM_FILTERS, INPUT_H, INPUT_W), dtype=np.float32)
            for f in range(NUM_FILTERS):
                w = conv_W[f, 0]
                for i in range(INPUT_H):
                    for j in range(INPUT_W):
                        patch = x_pad[:, 0, i:i+FILTER_SIZE, j:j+FILTER_SIZE]
                        out_conv[:, f, i, j] = np.sum(patch * w, axis=(1,2))
                out_conv[:, f] += conv_b[f]
            out_relu = np.maximum(out_conv, 0)
            gap = out_relu.mean(axis=(2,3))
            logits = gap @ fc_W.T + fc_b
            
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs.copy()
            grad_logits[np.arange(bsz), y_batch] -= 1.0
            grad_logits /= bsz
            
            grad_fc_W = grad_logits.T @ gap + L2 * fc_W
            grad_fc_b = grad_logits.sum(axis=0)
            grad_gap = grad_logits @ fc_W
            grad_relu = grad_gap[:, :, None, None] * (out_conv > 0)
            
            grad_conv_W = np.zeros_like(conv_W)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(NUM_FILTERS):
                grad_conv_b[f] = grad_relu[:, f].sum()
                for i in range(INPUT_H):
                    for j in range(INPUT_W):
                        patch = x_pad[:, 0, i:i+FILTER_SIZE, j:j+FILTER_SIZE]
                        grad = grad_relu[:, f, i, j, None, None]
                        grad_conv_W[f, 0] += np.sum(patch * grad, axis=0)
                grad_conv_W[f] += L2 * conv_W[f]
            
            grads = [grad_conv_W, grad_conv_b, grad_fc_W, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)
    
    header = struct.pack("<7I", 0x434E4E31, NUM_FILTERS, FILTER_SIZE, INPUT_H, INPUT_W, INPUT_C, NUM_CLASSES)
    w_bytes = conv_W.astype("<f4").tobytes()
    b_bytes = conv_b.astype("<f4").tobytes()
    fcw_bytes = fc_W.astype("<f4").tobytes()
    fcb_bytes = fc_b.astype("<f4").tobytes()
    out = header + w_bytes + b_bytes + fcw_bytes + fcb_bytes
    open(sys.argv[4], "wb").write(out)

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
    if (nw < 28) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights: magic mismatch\n"); return 3; }
    uint32_t num_filters = hd[1];
    uint32_t filter_size = hd[2];
    uint32_t input_h = hd[3];
    uint32_t input_w = hd[4];
    uint32_t input_c = hd[5];
    uint32_t num_classes = hd[6];
    if (input_c != 1 || filter_size != 3 || input_h != 8 || input_w != 8 || num_classes != 10) {
        fprintf(stderr, "unsupported architecture\n"); return 3;
    }
    long expected = 28 + (long)num_filters * input_c * filter_size * filter_size * 4
                       + (long)num_filters * 4
                       + (long)num_classes * num_filters * 4
                       + (long)num_classes * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    
    float *ptr = (float *)(wb + 28);
    float *conv_W = ptr; ptr += num_filters * input_c * filter_size * filter_size;
    float *conv_b = ptr; ptr += num_filters;
    float *fc_W = ptr; ptr += num_classes * num_filters;
    float *fc_b = ptr;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    
    float *conv_out = malloc(sizeof(float) * num_filters * input_h * input_w);
    float *gap = malloc(sizeof(float) * num_filters);
    float *logits = malloc(sizeof(float) * num_classes);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)(input_h * input_w * input_c)) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, input_h*input_w*input_c); return 3; }
        float input[8][8];
        for (int y = 0; y < input_h; y++) {
            for (int x_ = 0; x_ < input_w; x_++) {
                input[y][x_] = xi[y * input_w + x_] / 16.0f;
            }
        }
        for (int f = 0; f < num_filters; f++) {
            float bias = conv_b[f];
            for (int y = 0; y < input_h; y++) {
                for (int x_ = 0; x_ < input_w; x_++) {
                    float sum = bias;
                    for (int fy = 0; fy < filter_size; fy++) {
                        for (int fx = 0; fx < filter_size; fx++) {
                            int iy = y + fy - 1;
                            int ix = x_ + fx - 1;
                            float val = 0.0f;
                            if (iy >= 0 && iy < input_h && ix >= 0 && ix < input_w) {
                                val = input[iy][ix];
                            }
                            int w_idx = f * (filter_size * filter_size) + fy * filter_size + fx;
                            sum += val * conv_W[w_idx];
                        }
                    }
                    conv_out[f * input_h * input_w + y * input_w + x_] = sum > 0.0f ? sum : 0.0f;
                }
            }
        }
        for (int f = 0; f < num_filters; f++) {
            float sum = 0.0f;
            for (int y = 0; y < input_h; y++) {
                for (int x_ = 0; x_ < input_w; x_++) {
                    sum += conv_out[f * input_h * input_w + y * input_w + x_];
                }
            }
            gap[f] = sum / (input_h * input_w);
        }
        for (int c = 0; c < num_classes; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < num_filters; f++) {
                sum += gap[f] * fc_W[c * num_filters + f];
            }
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < num_classes; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    
    free(conv_out);
    free(gap);
    free(logits);
    free(wb);
    if (x) free(x);
    return 0;
}
```