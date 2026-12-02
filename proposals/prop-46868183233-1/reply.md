```hypothesis
A tiny 1D CNN with character embeddings (label-cnn) can capture local n-gram patterns via convolutions
and generalize better than Kneser-Ney on this small dataset. The model uses 32-d embeddings, 32 filters
of width 3, global max-pooling, and a linear output. If dev accuracy does not exceed 0.5157, the
hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# hyperparameters
EMB_DIM = 32
NUM_FILTERS = 32
KERNEL_SIZE = 3
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
PAD = KERNEL_SIZE // 2  # padding to keep length 16

# fixed class mapping from card
CLASS_CHARS = [
    "\n", " ", "!", "$", "&", "'", ",", "-", ".", "3", ":", ";", "?",
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
    "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
    "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z"
]
BYTE_TO_CLASS = {ord(c): i for i, c in enumerate(CLASS_CHARS)}
NUM_CLASSES = len(CLASS_CHARS)
CONTEXT_LEN = 16

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def to_indices(byte_seq):
    return np.array([BYTE_TO_CLASS.get(b, 0) for b in byte_seq], dtype=np.int32)

def softmax_cross_entropy_grad(logits, targets):
    # logits: (B, C), targets: (B,)
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), targets] -= 1.0
    return probs / B

def main():
    # card.json is not strictly needed because mapping is fixed, but we read it for compliance
    _ = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])

    n = len(X_bytes)
    X = np.zeros((n, CONTEXT_LEN), dtype=np.int32)
    for i, rec in enumerate(X_bytes):
        X[i] = to_indices(rec)
    y = np.array([BYTE_TO_CLASS.get(r[0], 0) for r in y_bytes], dtype=np.int32)

    rng = np.random.default_rng(SEED)

    # parameters
    embed = (rng.normal(0, 0.1, (NUM_CLASSES, EMB_DIM))).astype(np.float32)
    conv_w = (rng.normal(0, math.sqrt(2.0 / (EMB_DIM * KERNEL_SIZE)), (NUM_FILTERS, EMB_DIM, KERNEL_SIZE))).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, dtype=np.float32)
    lin_w = (rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_CLASSES, NUM_FILTERS))).astype(np.float32)
    lin_b = np.zeros(NUM_CLASSES, dtype=np.float32)

    params = [embed, conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward_batch(x_idx):
        # x_idx: (B, 16)
        B = x_idx.shape[0]
        # embedding
        e = embed[x_idx]  # (B, 16, 32)
        # pad
        e_pad = np.pad(e, ((0,0), (PAD, PAD), (0,0)), mode='constant')
        # conv
        conv_out = np.zeros((B, CONTEXT_LEN, NUM_FILTERS), dtype=np.float32)
        for f in range(NUM_FILTERS):
            for k in range(KERNEL_SIZE):
                conv_out[:, :, f] += np.dot(e_pad[:, k:k+CONTEXT_LEN, :], conv_w[f, :, k])
        conv_out += conv_b
        np.maximum(conv_out, 0, out=conv_out)  # ReLU
        # global max pool
        pooled = conv_out.max(axis=1)  # (B, 32)
        # linear
        logits = pooled @ lin_w.T + lin_b
        return logits, e, e_pad, conv_out, pooled

    def backward_batch(x_idx, y_true, logits, e, e_pad, conv_out, pooled):
        B = x_idx.shape[0]
        grad_logits = softmax_cross_entropy_grad(logits, y_true)  # (B, C)

        # linear grads
        grad_lin_w = grad_logits.T @ pooled  # (C, F)
        grad_lin_b = grad_logits.sum(axis=0)
        grad_pooled = grad_logits @ lin_w  # (B, F)

        # max pool grad
        grad_conv_out = np.zeros_like(conv_out)
        max_pos = conv_out.argmax(axis=1)  # (B, F)
        for b in range(B):
            for f in range(NUM_FILTERS):
                grad_conv_out[b, max_pos[b, f], f] = grad_pooled[b, f]

        # ReLU grad
        grad_conv_out[conv_out <= 0] = 0

        # conv grads
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = grad_conv_out.sum(axis=(0,1))
        grad_e_pad = np.zeros_like(e_pad)

        for f in range(NUM_FILTERS):
            for k in range(KERNEL_SIZE):
                # grad_conv_w[f, :, k] = sum_b grad_conv_out[b, :, f] * e_pad[b, k:k+CONTEXT_LEN, :]
                grad_conv_w[f, :, k] = np.dot(grad_conv_out[:, :, f].T, e_pad[:, k:k+CONTEXT_LEN, :]).sum(axis=0)
                # grad_e_pad[:, k:k+CONTEXT_LEN, :] += grad_conv_out[:, :, f:f+1] * conv_w[f:f+1, :, k]
                grad_e_pad[:, k:k+CONTEXT_LEN, :] += grad_conv_out[:, :, f:f+1] * conv_w[f:f+1, :, k]

        # embedding grad (remove padding)
        grad_e = grad_e_pad[:, PAD:PAD+CONTEXT_LEN, :]
        grad_embed = np.zeros_like(embed)
        np.add.at(grad_embed, x_idx, grad_e)

        return [grad_embed, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, e, e_pad, conv_out, pooled = forward_batch(xb)
            grads = backward_batch(xb, yb, logits, e, e_pad, conv_out, pooled)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                g += L2 * p
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # save weights
    # magic 0x434E4E31 ("CNN1"), then dims: context_len, num_classes, emb_dim, num_filters, kernel_size
    # then arrays in order: embed, conv_w, conv_b, lin_w, lin_b (all float32 little-endian)
    magic = 0x434E4E31
    header = struct.pack("<6i", magic, CONTEXT_LEN, NUM_CLASSES, EMB_DIM, NUM_FILTERS, KERNEL_SIZE)
    arrays = [embed, conv_w, conv_b, lin_w, lin_b]
    body = b"".join(arr.astype("<f4").tobytes() for arr in arrays)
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int CONTEXT_LEN = hd[1], NUM_CLASSES = hd[2], EMB_DIM = hd[3], NUM_FILTERS = hd[4], KERNEL_SIZE = hd[5];
    int PAD = KERNEL_SIZE / 2;
    long expected = 24
        + (long)NUM_CLASSES * EMB_DIM * 4
        + (long)NUM_FILTERS * EMB_DIM * KERNEL_SIZE * 4
        + (long)NUM_FILTERS * 4
        + (long)NUM_CLASSES * NUM_FILTERS * 4
        + (long)NUM_CLASSES * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *p = (float *)(hd + 6);
    float *embed = p; p += (long)NUM_CLASSES * EMB_DIM;
    float *conv_w = p; p += (long)NUM_FILTERS * EMB_DIM * KERNEL_SIZE;
    float *conv_b = p; p += NUM_FILTERS;
    float *lin_w = p; p += (long)NUM_CLASSES * NUM_FILTERS;
    float *lin_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // byte to class lookup (same as training)
    static const signed char byte2class[256] = {
        ['\n']=0, [' ']=1, ['!']=2, ['$']=3, ['&']=4, ['\'']=5, [',']=6, ['-']=7, ['.']=8, ['3']=9,
        [':']=10, [';']=11, ['?']=12,
        ['A']=13,['B']=14,['C']=15,['D']=16,['E']=17,['F']=18,['G']=19,['H']=20,['I']=21,['J']=22,
        ['K']=23,['L']=24,['M']=25,['N']=26,['O']=27,['P']=28,['Q']=29,['R']=30,['S']=31,['T']=32,
        ['U']=33,['V']=34,['W']=35,['X']=36,['Y']=37,['Z']=38,
        ['a']=39,['b']=40,['c']=41,['d']=42,['e']=43,['f']=44,['g']=45,['h']=46,['i']=47,['j']=48,
        ['k']=49,['l']=50,['m']=51,['n']=52,['o']=53,['p']=54,['q']=55,['r']=56,['s']=57,['t']=58,
        ['u']=59,['v']=60,['w']=61,['x']=62,['y']=63,['z']=64
    };

    float *e_pad = malloc(sizeof(float) * (CONTEXT_LEN + 2*PAD) * EMB_DIM);
    float *conv_out = malloc(sizeof(float) * CONTEXT_LEN * NUM_FILTERS);
    float *pooled = malloc(sizeof(float) * NUM_FILTERS);
    float *logits = malloc(sizeof(float) * NUM_CLASSES);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != CONTEXT_LEN) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, CONTEXT_LEN); return 3; }

        // embed + pad
        memset(e_pad, 0, (CONTEXT_LEN + 2*PAD) * EMB_DIM * sizeof(float));
        for (int t = 0; t < CONTEXT_LEN; t++) {
            int cls = byte2class[xi[t]];
            const float *emb = embed + (long)cls * EMB_DIM;
            float *dst = e_pad + (t + PAD) * EMB_DIM;
            memcpy(dst, emb, EMB_DIM * sizeof(float));
        }

        // conv + ReLU
        for (int f = 0; f < NUM_FILTERS; f++) {
            const float *cw = conv_w + (long)f * EMB_DIM * KERNEL_SIZE;
            float b = conv_b[f];
            for (int t = 0; t < CONTEXT_LEN; t++) {
                float sum = b;
                for (int kk = 0; kk < KERNEL_SIZE; kk++) {
                    const float *src = e_pad + (t + kk) * EMB_DIM;
                    const float *w = cw + kk * EMB_DIM;
                    for (int d = 0; d < EMB_DIM; d++) sum += src[d] * w[d];
                }
                conv_out[t * NUM_FILTERS + f] = sum > 0 ? sum : 0;
            }
        }

        // global max pool
        for (int f = 0; f < NUM_FILTERS; f++) {
            float m = conv_out[f];
            for (int t = 1; t < CONTEXT_LEN; t++) {
                float v = conv_out[t * NUM_FILTERS + f];
                if (v > m) m = v;
            }
            pooled[f] = m;
        }

        // linear
        for (int c = 0; c < NUM_CLASSES; c++) {
            float sum = lin_b[c];
            const float *lw = lin_w + (long)c * NUM_FILTERS;
            for (int f = 0; f < NUM_FILTERS; f++) sum += pooled[f] * lw[f];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < NUM_CLASSES; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```