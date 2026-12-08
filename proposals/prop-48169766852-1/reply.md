```hypothesis
Family: label-cnn, a character-level CNN with embeddings and multi-kernel convolutions (3,5,7) sharing weights across positions, capturing variable-length n-gram features discriminatively. It should beat Kneser-Ney by learning nonlinear combinations of n-grams and generalizing better on unseen contexts. If dev accuracy <= 0.5157 or CPU cost > 2x label-kn, the hypothesis fails.
```

```python
"""label-cnn: character-level CNN with embeddings and multi-kernel convolutions.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: embedding (256 x D), three conv1d kernels (3,5,7) with F filters each,
ReLU, global max pooling, linear to C classes. Adam lr=1e-3, L2=1e-4, batch=64.
Exported as float32: magic 0x434E4E31, d, D, num_kernels, ks[3], F, C,
then E[256*D], for each kernel: W_conv[D*k*F], b_conv[F], then W_lin[total_F*C], b_lin[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
D = 32            # embedding dimension
KERNEL_SIZES = (3, 5, 7)
F = 32            # filters per kernel
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 20
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy(logits, y):
    # logits: (batch, C), y: (batch,)
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    return loss, probs

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]  # 16
    assert d == 16
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embedding
    E = rng.uniform(-0.1, 0.1, (256, D)).astype(np.float32)
    # Convolutional kernels
    W_convs = []
    b_convs = []
    for k in KERNEL_SIZES:
        W = rng.uniform(-0.1, 0.1, (D * k, F)).astype(np.float32)
        b = np.zeros(F, dtype=np.float32)
        W_convs.append(W)
        b_convs.append(b)
    # Linear layer
    total_F = len(KERNEL_SIZES) * F
    W_lin = rng.uniform(-0.1, 0.1, (total_F, C)).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)

    # Pack parameters for Adam
    params = [E] + [p for pair in zip(W_convs, b_convs) for p in pair] + [W_lin, b_lin]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    steps_per_epoch = (n + BATCH - 1) // BATCH
    total_steps = min(MAX_EPOCHS * steps_per_epoch, (SAMPLES + BATCH - 1) // BATCH)

    for step in range(total_steps):
        if step % steps_per_epoch == 0:
            order = rng.permutation(n)
        batch_idx = order[(step % steps_per_epoch) * BATCH : (step % steps_per_epoch + 1) * BATCH]
        X_batch = X_bytes[batch_idx]
        y_batch = y[batch_idx]
        batch_size = len(X_batch)

        # Forward
        # Embedding
        X_emb = E[X_batch]  # (batch, 16, D)

        pools = []
        max_indices_list = []
        im2col_list = []
        conv_out_list = []

        for idx_k, k in enumerate(KERNEL_SIZES):
            out_len = d - k + 1
            # im2col: (batch, out_len, D*k)
            im2col = np.zeros((batch_size, out_len, D * k), dtype=np.float32)
            for p in range(out_len):
                im2col[:, p, :] = X_emb[:, p:p+k, :].reshape(batch_size, D * k)
            # Convolution
            conv_out = np.matmul(im2col, W_convs[idx_k]) + b_convs[idx_k]  # (batch, out_len, F)
            # ReLU
            np.maximum(conv_out, 0, out=conv_out)
            # Max pooling with indices
            pool = np.max(conv_out, axis=1)
            max_idx = np.argmax(conv_out, axis=1)
            pools.append(pool)
            max_indices_list.append(max_idx)
            im2col_list.append(im2col)
            conv_out_list.append(conv_out)

        concat = np.concatenate(pools, axis=1)  # (batch, total_F)
        logits = np.matmul(concat, W_lin) + b_lin  # (batch, C)

        loss, probs = softmax_cross_entropy(logits, y_batch)

        # Backward
        dlogits = probs
        dlogits[np.arange(batch_size), y_batch] -= 1.0
        dlogits /= batch_size

        # Linear gradients
        dW_lin = np.matmul(concat.T, dlogits) + L2 * W_lin
        db_lin = dlogits.sum(axis=0)
        dconcat = np.matmul(dlogits, W_lin.T)  # (batch, total_F)

        # Gradients for each kernel
        dW_convs = []
        db_convs = []
        dX_emb = np.zeros_like(X_emb)

        offset = 0
        for idx_k, k in enumerate(KERNEL_SIZES):
            Fk = F
            dpool = dconcat[:, offset:offset+Fk]
            offset += Fk

            max_idx = max_indices_list[idx_k]
            conv_out = conv_out_list[idx_k]
            im2col = im2col_list[idx_k]
            out_len = conv_out.shape[1]

            # Backprop through max pooling
            dconv_out = np.zeros_like(conv_out)
            batch_idx_arr = np.arange(batch_size)[:, None]
            filter_idx_arr = np.arange(Fk)[None, :]
            dconv_out[batch_idx_arr, max_idx, filter_idx_arr] = dpool

            # Backprop through ReLU
            dconv_out[conv_out <= 0] = 0

            # Backprop through linear convolution
            im2col_flat = im2col.reshape(-1, D * k)
            dconv_out_flat = dconv_out.reshape(-1, Fk)
            dW_conv = np.matmul(im2col_flat.T, dconv_out_flat) + L2 * W_convs[idx_k]
            db_conv = dconv_out_flat.sum(axis=0)
            dW_convs.append(dW_conv)
            db_convs.append(db_conv)

            # Gradient w.r.t im2col
            dim2col_flat = np.matmul(dconv_out_flat, W_convs[idx_k].T)
            dim2col = dim2col_flat.reshape(batch_size, out_len, D * k)

            # Accumulate to dX_emb
            for p in range(out_len):
                dX_emb[:, p:p+k, :] += dim2col[:, p, :].reshape(batch_size, k, D)

        # Embedding gradient
        dE = np.zeros_like(E)
        np.add.at(dE, X_batch.ravel(), dX_emb.reshape(-1, D))

        # Assemble gradients in same order as params
        grads = [dE]
        for dW_conv, db_conv in zip(dW_convs, db_convs):
            grads.append(dW_conv)
            grads.append(db_conv)
        grads.append(dW_lin)
        grads.append(db_lin)

        # Adam update
        t += 1
        for i, (p, gr) in enumerate(zip(params, grads)):
            m[i] = BETA1 * m[i] + (1 - BETA1) * gr
            v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
            m_hat = m[i] / (1 - BETA1 ** t)
            v_hat = v[i] / (1 - BETA2 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

        if step % 1000 == 0:
            print(f"step {step}/{total_steps} loss {loss:.4f}", file=sys.stderr)

    # Unpack updated parameters
    E = params[0]
    W_convs = params[1::2][:len(KERNEL_SIZES)]
    b_convs = params[2::2][:len(KERNEL_SIZES)]
    W_lin = params[-2]
    b_lin = params[-1]

    # Write weights
    magic = 0x434E4E31  # "CNN1"
    num_kernels = len(KERNEL_SIZES)
    header = struct.pack("<iiiiiii", magic, d, D, num_kernels, KERNEL_SIZES[0], KERNEL_SIZES[1], KERNEL_SIZES[2])
    header += struct.pack("<ii", F, C)
    out = header
    out += E.astype("<f4").tobytes()
    for idx_k in range(num_kernels):
        out += W_convs[idx_k].astype("<f4").tobytes()
        out += b_convs[idx_k].astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 36 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], num_kernels = hd[3];
    int ks[3] = {hd[4], hd[5], hd[6]};
    int F = hd[7], C = hd[8];
    if (d != 16 || num_kernels != 3 || C < 1 || C > 256) { fprintf(stderr, "bad header values\n"); return 3; }
    int total_F = num_kernels * F;

    // Expected weight size
    long expected = 36; // 9 int32
    expected += 256L * D * 4; // E
    for (int i = 0; i < num_kernels; i++) {
        expected += (long)D * ks[i] * F * 4; // W_conv
        expected += (long)F * 4;             // b_conv
    }
    expected += (long)total_F * C * 4; // W_lin
    expected += (long)C * 4;           // b_lin
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(wbuf + 36);
    float *E = ptr; ptr += 256 * D;
    float *W_convs[3], *b_convs[3];
    for (int i = 0; i < num_kernels; i++) {
        W_convs[i] = ptr; ptr += D * ks[i] * F;
        b_convs[i] = ptr; ptr += F;
    }
    float *W_lin = ptr; ptr += total_F * C;
    float *b_lin = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(16 * D * sizeof(float));
    float *pool = malloc(total_F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int p = 0; p < 16; p++) {
            const float *e = E + xi[p] * D;
            memcpy(emb + p * D, e, D * sizeof(float));
        }

        // Convolutions + max pooling
        int pool_idx = 0;
        for (int idx_k = 0; idx_k < num_kernels; idx_k++) {
            int ksize = ks[idx_k];
            int out_len = 16 - ksize + 1;
            float *W_conv = W_convs[idx_k];
            float *b_conv = b_convs[idx_k];
            for (int f = 0; f < F; f++) {
                float max_val = -1e30f;
                for (int p = 0; p < out_len; p++) {
                    float sum = b_conv[f];
                    for (int o = 0; o < ksize; o++) {
                        const float *emb_win = emb + (p + o) * D;
                        const float *w = W_conv + (o * D) * F + f; // W_conv[D*ksize][F] row-major: (o*D + d)*F + f
                        for (int d = 0; d < D; d++) {
                            sum += emb_win[d] * w[d * F];
                        }
                    }
                    if (sum > max_val) max_val = sum;
                }
                pool[pool_idx++] = max_val > 0.0f ? max_val : 0.0f;
            }
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int j = 0; j < total_F; j++) {
                sum += pool[j] * W_lin[j * C + c];
            }
            scores[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb); free(pool); free(scores);
    free(wbuf); free(x);
    return 0;
}
```