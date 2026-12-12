```hypothesis
Family: label-cnn — a tiny 1D CNN over learned character embeddings.
Why: The 16-byte context is a short character sequence; a CNN with multiple filter widths (2,3,4) captures local n-gram statistics with weight sharing, while embeddings give distributed representations that generalize better than sparse n-grams on only 24k training examples. This should beat interpolated Kneser-Ney (0.5157) by learning soft pattern matching.
Failure signal: If dev accuracy stays below 0.5157, the model lacks capacity or the CNN inductive bias is insufficient for this task.
```

```python
"""label-cnn: tiny 1D CNN over character embeddings for next-char prediction.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy+stdlib only.
Architecture: embed(65->E), conv1d widths [2,3,4] with F filters each + ReLU,
global max-pool per filter, linear to 65 classes. Adam, batch 64, epochs ~50.
Weights format (little-endian):
  magic=0x434E4E31, d=16, C=65, E, F, n_widths=3, widths[3];
  float32 emb[65*E];
  for each width: float32 W[F*w*E], b[F];
  float32 W_lin[total_filters*C], b_lin[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (would be chosen on tuning split; fixed here)
E = 16          # embedding dim
F = 32          # filters per width
WIDTHS = [2, 3, 4]
BATCH = 64
LR = 1e-3
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
SEED = 1
SAMPLES = 600000
MAX_EPOCHS = 100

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
    class_chars = card["class_chars"]   # list of 65 single-char strings
    # map byte value -> class index
    byte_to_idx = np.full(256, -1, dtype=np.int32)
    for idx, ch in enumerate(class_chars):
        byte_to_idx[ord(ch)] = idx

    # load data
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_raw = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    n = X_raw.shape[0]
    # map to indices
    X = byte_to_idx[X_raw].astype(np.int32)
    y = byte_to_idx[y_raw].astype(np.int64)
    assert (X >= 0).all() and (y >= 0).all()

    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.normal(0, 0.1, (65, E))).astype(np.float32)
    conv_W = []
    conv_b = []
    for w in WIDTHS:
        conv_W.append((rng.normal(0, math.sqrt(2.0/(w*E)), (F, w, E))).astype(np.float32))
        conv_b.append(np.zeros(F, np.float32))
    total_filters = F * len(WIDTHS)
    W_lin = (rng.normal(0, math.sqrt(2.0/total_filters), (total_filters, C))).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [emb] + [p for pair in zip(conv_W, conv_b) for p in pair] + [W_lin, b_lin]
    states = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(X_batch):
        # X_batch: (B, d) int32
        B = X_batch.shape[0]
        # embedding
        x = emb[X_batch]                     # (B, d, E)
        pooled = []
        for wi, w in enumerate(WIDTHS):
            W = conv_W[wi]   # (F, w, E)
            b = conv_b[wi]   # (F,)
            out_len = d - w + 1
            # conv: (B, out_len, F)
            conv_out = np.zeros((B, out_len, F), np.float32)
            for i in range(out_len):
                # x[:, i:i+w, :]  (B, w, E)
                # einsum: bij, fje -> bfe
                conv_out[:, i, :] = np.einsum('bje,fje->bf', x[:, i:i+w, :], W) + b
            conv_out = np.maximum(conv_out, 0)  # ReLU
            # global max pool over time
            pooled.append(conv_out.max(axis=1))   # (B, F)
        feat = np.concatenate(pooled, axis=1)      # (B, total_filters)
        logits = feat @ W_lin + b_lin              # (B, C)
        return logits, feat

    def loss_and_grad(X_batch, y_batch):
        B = X_batch.shape[0]
        logits, feat = forward(X_batch)
        # softmax cross-entropy
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        # gradient on logits
        dlogits = probs.copy()
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B
        # linear grad
        dW_lin = feat.T @ dlogits
        db_lin = dlogits.sum(axis=0)
        dfeat = dlogits @ W_lin.T
        # conv grads
        dconv_W = [np.zeros_like(W) for W in conv_W]
        dconv_b = [np.zeros_like(b) for b in conv_b]
        demb = np.zeros_like(emb)
        # backprop through pooling and conv
        start = 0
        for wi, w in enumerate(WIDTHS):
            F_w = F
            dpool = dfeat[:, start:start+F_w]   # (B, F)
            start += F_w
            # max pool: gradient only to max positions
            W = conv_W[wi]
            b = conv_b[wi]
            out_len = d - w + 1
            # recompute conv_out to know max positions
            conv_out = np.zeros((B, out_len, F_w), np.float32)
            for i in range(out_len):
                conv_out[:, i, :] = np.einsum('bje,fje->bf', x[:, i:i+w, :], W) + b
            conv_out_relu = np.maximum(conv_out, 0)
            max_vals = conv_out_relu.max(axis=1, keepdims=True)  # (B, 1, F)
            mask = (conv_out_relu == max_vals)  # (B, out_len, F)
            # distribute dpool to masked positions (if multiple max, split evenly)
            count = mask.sum(axis=1, keepdims=True)  # (B, 1, F)
            dconv = np.zeros_like(conv_out)
            for i in range(out_len):
                dconv[:, i, :] = dpool * (mask[:, i, :] / count)
            # only where relu > 0
            dconv[conv_out <= 0] = 0.0
            # gradient wrt W and b
            for i in range(out_len):
                xi = x[:, i:i+w, :]  # (B, w, E)
                di = dconv[:, i, :]  # (B, F)
                # dW += di^T @ xi  (F, w, E)
                dconv_W[wi] += np.einsum('bf,bje->fje', di, xi)
                dconv_b[wi] += di.sum(axis=0)
                # demb
                demb[X_batch[:, i:i+w]] += np.einsum('bf,fje->bje', di, W)
        # embedding grad already accumulated in demb
        grads = [demb]
        for wi in range(len(WIDTHS)):
            grads.append(dconv_W[wi])
            grads.append(dconv_b[wi])
        grads.append(dW_lin)
        grads.append(db_lin)
        return loss, grads

    t = 0
    steps_per_epoch = max(1, n // BATCH)
    max_steps = min(MAX_EPOCHS * steps_per_epoch, SAMPLES // BATCH + 1)
    for step in range(max_steps):
        if step % steps_per_epoch == 0:
            order = rng.permutation(n)
        s = (step % steps_per_epoch) * BATCH
        idx = order[s:s+BATCH]
        Xb, yb = X[idx], y[idx]
        loss, grads = loss_and_grad(Xb, yb)
        t += 1
        for p, g, (m, v) in zip(params, grads, states):
            m *= BETA1; m += (1 - BETA1) * g
            v *= BETA2; v += (1 - BETA2) * g * g
            m_hat = m / (1 - BETA1 ** t)
            v_hat = v / (1 - BETA2 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # write weights
    magic = 0x434E4E31  # 'CNN1'
    n_widths = len(WIDTHS)
    header = struct.pack("<iiiiii", magic, d, C, E, F, n_widths)
    widths_bytes = struct.pack(f"<{n_widths}i", *WIDTHS)
    out = header + widths_bytes
    out += emb.astype("<f4").tobytes()
    for wi in range(n_widths):
        out += conv_W[wi].astype("<f4").tobytes()
        out += conv_b[wi].astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (context). Output record: 1 byte (class index).
 * Weights format matches train.py. */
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

/* class_chars from the card, in order */
static const char *class_chars = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], E = hd[3], F = hd[4], n_widths = hd[5];
    if (d != 16 || C != 65 || n_widths != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int widths[3];
    memcpy(widths, wbuf + 24, 12);
    if (widths[0] != 2 || widths[1] != 3 || widths[2] != 4) { fprintf(stderr, "unexpected widths\n"); return 3; }

    const float *p = (const float *)(wbuf + 36);
    const float *emb = p; p += 65 * E;
    const float *conv_W[3], *conv_b[3];
    for (int wi = 0; wi < 3; wi++) {
        int w = widths[wi];
        conv_W[wi] = p; p += F * w * E;
        conv_b[wi] = p; p += F;
    }
    int total_filters = F * 3;
    const float *W_lin = p; p += total_filters * C;
    const float *b_lin = p; p += C;

    /* byte -> class index lookup */
    uint8_t byte_to_idx[256];
    for (int i = 0; i < 256; i++) byte_to_idx[i] = 0;
    for (int i = 0; i < 65; i++) byte_to_idx[(unsigned char)class_chars[i]] = i;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(total_filters * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *conv_out = malloc(15 * F * sizeof(float));  // max out_len = 15 (for width 2)
    float *emb_seq = malloc(16 * E * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        /* embedding lookup */
        for (int t = 0; t < 16; t++) {
            const float *e = emb + byte_to_idx[xi[t]] * E;
            memcpy(emb_seq + t * E, e, E * sizeof(float));
        }

        int feat_idx = 0;
        for (int wi = 0; wi < 3; wi++) {
            int w = widths[wi];
            int out_len = 16 - w + 1;
            const float *W = conv_W[wi];
            const float *b = conv_b[wi];
            /* convolution + ReLU */
            for (int t = 0; t < out_len; t++) {
                for (int f = 0; f < F; f++) {
                    float sum = b[f];
                    const float *wf = W + f * w * E;
                    for (int u = 0; u < w; u++) {
                        const float *xu = emb_seq + (t + u) * E;
                        for (int v = 0; v < E; v++) sum += xu[v] * wf[u * E + v];
                    }
                    conv_out[t * F + f] = sum > 0 ? sum : 0;
                }
            }
            /* global max pool */
            for (int f = 0; f < F; f++) {
                float mx = conv_out[f];
                for (int t = 1; t < out_len; t++) {
                    float v = conv_out[t * F + f];
                    if (v > mx) mx = v;
                }
                feat[feat_idx++] = mx;
            }
        }

        /* linear layer */
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < total_filters; f++) sum += feat[f] * W_lin[f * C + c];
            logits[c] = sum;
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```