```hypothesis
label-cnn: tiny 1D CNN (embed 256→16, conv kernels 2/3/4 with 32 filters each, ReLU, global max-pool, linear to 65 classes).
Directly discriminative, captures local n-gram interactions non-linearly; ~15k params, ~5k FLOPs/item.
Beats label-kn (0.5157) by optimizing cross-entropy not likelihood. Fails if dev acc ≤ 0.51 or Ir/item > 50k.
```
```python
import json, math, struct, sys
import numpy as np

E, F, KERNELS = 16, 32, (2, 3, 4)
C = 65
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(scores, y):
    B = scores.shape[0]
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs.astype(np.float32) / B

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 16 and card["classes"] == 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 16)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # parameters
    W_emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0/256)).astype(np.float32)
    conv_W = []
    conv_b = []
    for K in KERNELS:
        conv_W.append((rng.uniform(-1, 1, (K, E, F)) * math.sqrt(6.0/(K*E))).astype(np.float32))
        conv_b.append(np.zeros(F, np.float32))
    W_lin = (rng.uniform(-1, 1, (3*F, C)) * math.sqrt(6.0/(3*F))).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_emb] + conv_W + conv_b + [W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            B = xb.shape[0]

            # forward
            emb = W_emb[xb]  # (B,16,E)
            conv_outs = []
            pool_outs = []
            pool_argmax = []
            for ki, K in enumerate(KERNELS):
                P = 16 - K + 1
                out = np.zeros((B, P, F), np.float32)
                for p in range(P):
                    window = emb[:, p:p+K, :]  # (B,K,E)
                    out[:, p, :] = np.einsum('bke,kef->bf', window, conv_W[ki]) + conv_b[ki]
                out = np.maximum(out, 0)  # ReLU
                conv_outs.append(out)
                argmax = out.argmax(axis=1)  # (B,F)
                pool_argmax.append(argmax)
                pool = out[np.arange(B)[:,None], argmax, np.arange(F)]  # (B,F)
                pool_outs.append(pool)
            pooled = np.concatenate(pool_outs, axis=1)  # (B, 3F)
            scores = pooled @ W_lin + b_lin  # (B,C)

            # loss grad
            dscores = softmax_cross_entropy_grad(scores, yb)

            # backward
            grads = [np.zeros_like(p) for p in params]
            # linear
            grads[-2] = pooled.T @ dscores + L2 * W_lin
            grads[-1] = dscores.sum(axis=0)
            dpooled = dscores @ W_lin.T  # (B, 3F)

            # pooling & conv
            d_emb = np.zeros_like(emb)
            param_idx = 1
            for ki, K in enumerate(KERNELS):
                P = 16 - K + 1
                dpool = dpooled[:, ki*F:(ki+1)*F]  # (B,F)
                # maxpool backward
                dconv = np.zeros((B, P, F), np.float32)
                dconv[np.arange(B)[:,None], pool_argmax[ki], np.arange(F)] = dpool
                # ReLU backward
                dconv[conv_outs[ki] <= 0] = 0.0
                # conv backward
                grads[param_idx] = np.zeros_like(conv_W[ki])  # W
                grads[param_idx+1] = dconv.sum(axis=(0,1)) + L2 * conv_b[ki]  # b
                for p in range(P):
                    window = emb[:, p:p+K, :]  # (B,K,E)
                    grads[param_idx] += np.einsum('bke,bf->kef', window, dconv[:, p, :])
                    d_emb[:, p:p+K, :] += np.einsum('bf,kef->bke', dconv[:, p, :], conv_W[ki])
                grads[param_idx] += L2 * conv_W[ki]
                param_idx += 2

            # embedding backward
            grads[0].fill(0)
            np.add.at(grads[0], xb, d_emb)
            grads[0] += L2 * W_emb

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    MAGIC = 0x434E4E31  # 'CNN1' little-endian
    header = struct.pack("<iiiii", MAGIC, E, F, len(KERNELS), C)
    kernel_bytes = struct.pack(f"<{len(KERNELS)}i", *KERNELS)
    body = bytearray()
    body += W_emb.astype("<f4").tobytes()
    for ki in range(len(KERNELS)):
        body += conv_W[ki].astype("<f4").tobytes()
        body += conv_b[ki].astype("<f4").tobytes()
    body += W_lin.astype("<f4").tobytes()
    body += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + kernel_bytes + body)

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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int E = hd[1], F = hd[2], nk = hd[3], C = hd[4];
    if (C != 65 || nk != 3) { fprintf(stderr, "bad header dims\n"); return 3; }
    int kernels[3];
    memcpy(kernels, wb + 20, 3*sizeof(int32_t));
    if (kernels[0]!=2 || kernels[1]!=3 || kernels[2]!=4) { fprintf(stderr, "bad kernels\n"); return 3; }

    const float *p = (const float *)(wb + 20 + 12);
    const float *W_emb = p; p += 256 * E;
    const float *conv_W[3], *conv_b[3];
    for (int ki=0; ki<3; ki++) {
        int K = kernels[ki];
        conv_W[ki] = p; p += K * E * F;
        conv_b[ki] = p; p += F;
    }
    const float *W_lin = p; p += 3*F * C;
    const float *b_lin = p; p += C;
    if ((unsigned char *)p != wb + nw) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float emb[16][16];
    float pooled[96];
    float scores[65];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        for (int t=0; t<16; t++) {
            const float *row = W_emb + xi[t] * E;
            for (int e=0; e<E; e++) emb[t][e] = row[e];
        }

        int pool_idx = 0;
        for (int ki=0; ki<3; ki++) {
            int K = kernels[ki];
            int P = 16 - K + 1;
            for (int f=0; f<F; f++) {
                float maxv = -1e30f;
                for (int p=0; p<P; p++) {
                    float sum = conv_b[ki][f];
                    for (int kk=0; kk<K; kk++) {
                        const float *w = conv_W[ki] + (kk*E + 0)*F + f;
                        const float *e = emb[p+kk];
                        for (int ee=0; ee<E; ee++) sum += e[ee] * w[ee*F];
                    }
                    if (sum > maxv) maxv = sum;
                }
                if (maxv < 0) maxv = 0;
                pooled[pool_idx++] = maxv;
            }
        }

        for (int c=0; c<C; c++) {
            float sum = b_lin[c];
            for (int j=0; j<3*F; j++) sum += pooled[j] * W_lin[j*C + c];
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c=1; c<C; c++) if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```