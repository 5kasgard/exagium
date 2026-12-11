```hypothesis
We propose label-dcnn: a dilated 1D CNN over learned character embeddings. Multiple dilations (1,2,4) with kernel size 3 capture n-gram features at different scales; global max-pooling per filter yields a fixed-size representation fed to a linear classifier. This architecture is tailored for fixed-length byte context, models longer-range dependencies than standard n-grams, and stays lightweight for fast C inference. If dev accuracy does not exceed 0.5157 (the Kneser-Ney baseline), the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# hyperparameters (fixed, no tuning split used)
SEED = 1
E = 8                # embedding dimension
F = 16               # filters per dilation
DILATIONS = [1, 2, 4]
KERNEL_SIZE = 3
BATCH = 128
LR = 1e-3
L2 = 1e-4
EPOCHS = 20
SAMPLES = 600000

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # parameters
    embed = (rng.normal(0, 1/math.sqrt(E), (256, E))).astype(np.float32)
    conv_w = []
    conv_b = []
    for _ in DILATIONS:
        w = (rng.normal(0, math.sqrt(2.0/(E*KERNEL_SIZE)), (F, E, KERNEL_SIZE))).astype(np.float32)
        b = np.zeros(F, np.float32)
        conv_w.append(w); conv_b.append(b)
    dense_in = len(DILATIONS) * F
    dense_w = (rng.normal(0, math.sqrt(2.0/dense_in), (dense_in, C))).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [embed] + conv_w + conv_b + [dense_w, dense_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # pre-allocate buffers for forward/backward
    def forward_batch(xb):
        B = xb.shape[0]
        emb = embed[xb]                       # (B, d, E)
        pooled_list = []
        max_idx_list = []
        conv_out_list = []
        padded_list = []
        for idx, dil in enumerate(DILATIONS):
            w = conv_w[idx]; b = conv_b[idx]
            pad = dil
            padded = np.pad(emb, ((0,0), (pad,pad), (0,0)), mode='constant')  # (B, d+2*pad, E)
            padded_list.append(padded)
            out = np.zeros((B, d, F), np.float32)
            max_idx = np.zeros((B, F), np.int32)
            for t_ in range(d):
                for f in range(F):
                    patch = padded[:, t_ + np.arange(KERNEL_SIZE)*dil, :]     # (B, K, E)
                    vals = np.sum(patch * w[f], axis=(1,2)) + b[f]
                    out[:, t_, f] = vals
            relu = np.maximum(out, 0)
            conv_out_list.append(out)
            max_idx = np.argmax(relu, axis=1)
            max_idx_list.append(max_idx)
            pooled = relu[np.arange(B)[:,None], max_idx, np.arange(F)]
            pooled_list.append(pooled)
        concat = np.concatenate(pooled_list, axis=1)   # (B, dense_in)
        logits = concat @ dense_w + dense_b
        return logits, (emb, padded_list, conv_out_list, max_idx_list, pooled_list, concat)

    def loss_and_grad(logits, yb):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()
        grad = probs.copy()
        grad[np.arange(B), yb] -= 1.0
        grad /= B
        return loss, grad

    def backward_batch(xb, yb, logits, cache, dlogits):
        B = xb.shape[0]
        emb, padded_list, conv_out_list, max_idx_list, pooled_list, concat = cache
        # dense
        d_dense_w = concat.T @ dlogits
        d_dense_b = dlogits.sum(axis=0)
        d_concat = dlogits @ dense_w.T
        # split per dilation
        d_pooled = np.split(d_concat, len(DILATIONS), axis=1)
        d_emb = np.zeros_like(emb)
        d_conv_w = []
        d_conv_b = []
        for idx, dil in enumerate(DILATIONS):
            w = conv_w[idx]
            padded = padded_list[idx]
            conv_out = conv_out_list[idx]
            max_idx = max_idx_list[idx]
            dp = d_pooled[idx]  # (B, F)
            # max-pool backward
            d_relu = np.zeros((B, d, F), np.float32)
            d_relu[np.arange(B)[:,None], max_idx, np.arange(F)] = dp
            # ReLU backward
            d_relu *= (conv_out > 0)
            # conv backward
            dw = np.zeros_like(w)
            db = np.zeros_like(conv_b[idx])
            dpadded = np.zeros_like(padded)
            for t_ in range(d):
                for f in range(F):
                    g = d_relu[:, t_, f]          # (B,)
                    if np.all(g == 0): continue
                    patch = padded[:, t_ + np.arange(KERNEL_SIZE)*dil, :]   # (B, K, E)
                    dw[f] += (patch * g[:, None, None]).sum(axis=0)
                    db[f] += g.sum()
                    dpadded[:, t_ + np.arange(KERNEL_SIZE)*dil, :] += g[:, None, None] * w[f]
            d_conv_w.append(dw)
            d_conv_b.append(db)
            # remove padding
            pad = dil
            d_emb += dpadded[:, pad:pad+d, :]
        # embedding gradient
        d_embed = np.zeros_like(embed)
        np.add.at(d_embed, xb, d_emb)
        # L2 regularization
        d_dense_w += L2 * dense_w
        for i in range(len(DILATIONS)):
            d_conv_w[i] += L2 * conv_w[i]
        d_embed += L2 * embed
        return [d_embed] + d_conv_w + d_conv_b + [d_dense_w, d_dense_b]

    # training loop
    max_epochs = min(EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, cache = forward_batch(xb)
            loss, dlogits = loss_and_grad(logits, yb)
            grads = backward_batch(xb, yb, logits, cache, dlogits)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            epoch_loss += loss * len(idx)
            batches += 1
        # print(f"epoch {epoch+1}/{max_epochs} loss {epoch_loss/n:.4f}", file=sys.stderr)

    # pack weights
    # header: magic, d, E, F, num_dilations, dilations..., KERNEL_SIZE, C
    header = struct.pack("<iiiii", 0x44434E4E, d, E, F, len(DILATIONS))
    for dil in DILATIONS:
        header += struct.pack("<i", dil)
    header += struct.pack("<ii", KERNEL_SIZE, C)
    out = header
    out += embed.astype("<f4").tobytes()
    for i in range(len(DILATIONS)):
        out += conv_w[i].astype("<f4").tobytes()
    for i in range(len(DILATIONS)):
        out += conv_b[i].astype("<f4").tobytes()
    out += dense_w.astype("<f4").tobytes()
    out += dense_b.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 4) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x44434E4E) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    int d = hd[1], E = hd[2], F = hd[3], num_dil = hd[4];
    if (num_dil < 1 || num_dil > 8) { fprintf(stderr, "bad num_dil\n"); return 3; }
    int *dil = (int *)&hd[5];
    int kernel_size = dil[num_dil];
    int C = dil[num_dil + 1];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad header\n"); return 3; }

    size_t offset = 5 + num_dil + 2; // header ints
    float *p = (float *)(hd + offset);
    float *embed = p; p += 256 * E;
    float **conv_w = malloc(num_dil * sizeof(float*));
    float **conv_b = malloc(num_dil * sizeof(float*));
    for (int i = 0; i < num_dil; i++) {
        conv_w[i] = p; p += F * E * kernel_size;
    }
    for (int i = 0; i < num_dil; i++) {
        conv_b[i] = p; p += F;
    }
    float *dense_w = p; p += num_dil * F * C;
    float *dense_b = p; p += C;
    // validate size
    long expected = (long)offset * 4 + (char *)p - (char *)wb;
    if (expected != nw) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_buf = malloc(d * E * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(num_dil * F * sizeof(float));
    float *concat = malloc(num_dil * F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // embed
        for (int t = 0; t < d; t++) {
            float *dst = emb_buf + t * E;
            const float *src = embed + xi[t] * E;
            memcpy(dst, src, E * sizeof(float));
        }
        int concat_idx = 0;
        for (int di = 0; di < num_dil; di++) {
            int dil_val = dil[di];
            int pad = dil_val;
            float *w = conv_w[di];
            float *b = conv_b[di];
            // convolution
            for (int t = 0; t < d; t++) {
                for (int f = 0; f < F; f++) {
                    float sum = b[f];
                    for (int kk = 0; kk < kernel_size; kk++) {
                        int src_t = t + (kk - 1) * dil_val; // with zero padding
                        if (src_t >= 0 && src_t < d) {
                            const float *emb_src = emb_buf + src_t * E;
                            const float *w_src = w + f * E * kernel_size + kk * E;
                            for (int e = 0; e < E; e++) sum += emb_src[e] * w_src[e];
                        }
                    }
                    conv_out[t * F + f] = sum > 0 ? sum : 0; // ReLU
                }
            }
            // max pool
            for (int f = 0; f < F; f++) {
                float best = conv_out[f];
                for (int t = 1; t < d; t++) {
                    float val = conv_out[t * F + f];
                    if (val > best) best = val;
                }
                pooled[concat_idx++] = best;
            }
        }
        // dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int j = 0; j < num_dil * F; j++) sum += pooled[j] * dense_w[j * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```