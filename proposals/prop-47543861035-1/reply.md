```hypothesis
A 1D CNN with shared embeddings and multiple kernel sizes (3,4,5) captures variable-length n-gram features and generalizes better than fixed-order Kneser-Ney. The model uses embedding size 64, 128 filters per kernel, global max pooling, and a final linear layer. If dev accuracy ≤ 0.52, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
E, F = 64, 128          # embedding dim, filters per kernel
KERNELS = (3, 4, 5)     # kernel sizes
C = 65                  # classes (fixed by task)
D = 16                  # context length (fixed by task)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D and card["classes"] == C
    class_chars = card["class_chars"]
    byte_to_idx = {ord(ch): i for i, ch in enumerate(class_chars)}

    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([byte_to_idx[r[0]] for r in records(sys.argv[3])], dtype=np.int64)

    # map input bytes to indices 0..64
    X = np.vectorize(byte_to_idx.get)(X_raw)

    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.uniform(-1, 1, (C, E)) * math.sqrt(6.0 / C)).astype(np.float32)
    conv_w = []
    conv_b = []
    for k in KERNELS:
        fan_in = E * k
        w = (rng.uniform(-1, 1, (F, fan_in)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
        b = np.zeros(F, np.float32)
        conv_w.append(w)
        conv_b.append(b)
    fc_in = F * len(KERNELS)
    fc_w = (rng.uniform(-1, 1, (fc_in, C)) * math.sqrt(6.0 / fc_in)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [emb] + conv_w + conv_b + [fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(X_batch):
        # X_batch: (B, D) int32
        B = X_batch.shape[0]
        # embedding lookup
        x = emb[X_batch]                     # (B, D, E)
        # conv + relu + maxpool for each kernel
        pools = []
        for idx, k in enumerate(KERNELS):
            w = conv_w[idx]                  # (F, E*k)
            b = conv_b[idx]                  # (F,)
            out_len = D - k + 1
            # im2col: (B, out_len, E*k)
            cols = np.lib.stride_tricks.sliding_window_view(x, (k, E), axis=(1,2)).reshape(B, out_len, -1)
            # (B, out_len, F)
            conv_out = cols @ w.T + b
            relu_out = np.maximum(conv_out, 0)
            # max over time
            pool = relu_out.max(axis=1)      # (B, F)
            pools.append(pool)
        feat = np.concatenate(pools, axis=1) # (B, fc_in)
        logits = feat @ fc_w + fc_b          # (B, C)
        return logits, feat, pools, cols_list if False else None

    def loss_and_grad(X_batch, y_batch):
        B = X_batch.shape[0]
        # forward
        x = emb[X_batch]                     # (B, D, E)
        pools = []
        conv_outs = []
        cols_list = []
        for idx, k in enumerate(KERNELS):
            w = conv_w[idx]
            b = conv_b[idx]
            out_len = D - k + 1
            cols = np.lib.stride_tricks.sliding_window_view(x, (k, E), axis=(1,2)).reshape(B, out_len, -1)
            cols_list.append(cols)
            conv_out = cols @ w.T + b        # (B, out_len, F)
            conv_outs.append(conv_out)
            relu_out = np.maximum(conv_out, 0)
            pool = relu_out.max(axis=1)      # (B, F)
            pools.append(pool)
        feat = np.concatenate(pools, axis=1) # (B, fc_in)
        logits = feat @ fc_w + fc_b          # (B, C)

        # softmax + cross entropy
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_batch]).mean()

        # gradient
        dlogits = probs
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B

        # fc
        dfc_w = feat.T @ dlogits
        dfc_b = dlogits.sum(axis=0)
        dfeat = dlogits @ fc_w.T             # (B, fc_in)

        # backprop through pooling and conv
        demb = np.zeros_like(emb)
        dconv_w = [np.zeros_like(w) for w in conv_w]
        dconv_b = [np.zeros_like(b) for b in conv_b]

        offset = 0
        for idx, k in enumerate(KERNELS):
            Fk = F
            dpool = dfeat[:, offset:offset+Fk]   # (B, F)
            offset += Fk
            relu_out = np.maximum(conv_outs[idx], 0)
            # max pooling gradient: route to max positions
            # find max indices
            max_idx = np.argmax(conv_outs[idx], axis=1)   # (B, F)
            # create mask
            B_, out_len, _ = conv_outs[idx].shape
            mask = np.zeros((B_, out_len, Fk), dtype=bool)
            mask[np.arange(B_)[:,None], max_idx, np.arange(Fk)] = True
            drelu = np.where(mask, dpool[:,None,:], 0.0)   # (B, out_len, F)
            drelu = drelu * (conv_outs[idx] > 0)
            # conv gradient
            cols = cols_list[idx]              # (B, out_len, E*k)
            dconv_w[idx] = drelu.transpose(0,2,1).reshape(-1, Fk).T @ cols.reshape(-1, E*k)
            dconv_b[idx] = drelu.sum(axis=(0,1))
            dcols = drelu @ conv_w[idx]        # (B, out_len, E*k)
            # accumulate to embedding gradient
            # dcols needs to be added to the corresponding embedding positions
            # we use a loop over positions for simplicity (D=16 small)
            dcols_reshaped = dcols.reshape(B, out_len, k, E)
            for pos in range(k):
                demb[X_batch[:, pos:pos+out_len].ravel()] += dcols_reshaped[:,:,pos,:].reshape(-1, E)
        return loss, [demb] + dconv_w + dconv_b + [dfc_w, dfc_b]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            loss, grads = loss_and_grad(Xb, yb)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # magic: 0x434E4E31 ('CNN1')
    # int32: magic, D, E, F, C, K1, K2, K3
    hdr = struct.pack("<8i", 0x434E4E31, D, E, F, C, *KERNELS)
    out = hdr
    out += emb.astype("<f4").tobytes()
    for w in conv_w:
        out += w.astype("<f4").tobytes()
    for b in conv_b:
        out += b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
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
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 32 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int D = hd[1], E = hd[2], F = hd[3], C = hd[4];
    int K1 = hd[5], K2 = hd[6], K3 = hd[7];
    int kernels[3] = {K1, K2, K3};
    if (C < 1 || C > 256 || D != 16) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 32
        + (long)C * E * 4
        + 3L * ( (long)F * E * 4 + (long)F * 4 )
        + (long)(3*F) * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 8);
    const float *emb = p; p += (long)C * E;
    const float *conv_w[3], *conv_b[3];
    for (int i=0;i<3;i++) { conv_w[i] = p; p += (long)F * E * kernels[i]; }
    for (int i=0;i<3;i++) { conv_b[i] = p; p += F; }
    const float *fc_w = p; p += (long)3*F * C;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * 3 * F);
    float *logits = malloc(sizeof(float) * C);
    float *conv_out = malloc(sizeof(float) * F * 16); // max out_len 14

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }

        // embedding lookup for each position
        float x_emb[16][64]; // D=16, E=64 max
        for (int j=0;j<D;j++) {
            const float *e = emb + (long)xi[j] * E;
            memcpy(x_emb[j], e, E * sizeof(float));
        }

        // conv + relu + maxpool for each kernel
        int feat_idx = 0;
        for (int ki=0; ki<3; ki++) {
            int k = kernels[ki];
            int out_len = D - k + 1;
            const float *w = conv_w[ki];
            const float *b = conv_b[ki];
            // for each filter
            for (int f=0; f<F; f++) {
                float maxv = -1e30f;
                for (int t=0; t<out_len; t++) {
                    float sum = b[f];
                    for (int kk=0; kk<k; kk++) {
                        const float *xk = x_emb[t+kk];
                        const float *wk = w + (long)f * E * k + kk * E;
                        for (int e=0; e<E; e++) sum += xk[e] * wk[e];
                    }
                    if (sum > 0 && sum > maxv) maxv = sum;
                }
                if (maxv == -1e30f) maxv = 0.0f; // all negative
                feat[feat_idx++] = maxv;
            }
        }

        // fc
        for (int c=0; c<C; c++) {
            float sum = fc_b[c];
            for (int f=0; f<3*F; f++) sum += feat[f] * fc_w[(long)f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c=1; c<C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```