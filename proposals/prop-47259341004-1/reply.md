```hypothesis
Family: label-rnn (character-level vanilla RNN with prefix training).
Why: Kneser-Ney models fixed-order contexts independently; a small RNN shares parameters across all 16 positions, learns distributed character embeddings, and trains on 16× more examples (all prefixes of each 17-byte sequence). This should capture sequential regularities (e.g., 'q'→'u', morphological patterns) more data-efficiently than count-based smoothing.
Failure mode: If dev accuracy ≤ 0.5157, the 24k training sequences are too sparse for the RNN to generalize better than Kneser-Ney's strong backoff priors.
```
```python
import json, math, struct, sys
import numpy as np

EMBED_DIM = 16
HIDDEN_DIM = 32
BATCH = 64
LR = 0.01
L2 = 1e-4
EPOCHS = 20
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    vocab = card["classes"]
    context_len = card["input"]["bytes"]
    contexts = records(sys.argv[2])
    targets = records(sys.argv[3])
    seqs = [c + t for c, t in zip(contexts, targets)]
    data = np.frombuffer(b"".join(seqs), dtype=np.uint8).reshape(-1, context_len + 1)
    N = data.shape[0]
    rng = np.random.default_rng(SEED)
    def xavier(fan_in, fan_out):
        return rng.uniform(-math.sqrt(6/(fan_in+fan_out)), math.sqrt(6/(fan_in+fan_out))).astype(np.float32)
    embed = xavier(vocab, EMBED_DIM)
    W_xh = xavier(EMBED_DIM, HIDDEN_DIM)
    W_hh = xavier(HIDDEN_DIM, HIDDEN_DIM)
    b_h = np.zeros(HIDDEN_DIM, np.float32)
    W_hy = xavier(HIDDEN_DIM, vocab)
    b_y = np.zeros(vocab, np.float32)
    params = [embed, W_xh, W_hh, b_h, W_hy, b_y]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    indices = np.arange(N)
    for _ in range(EPOCHS):
        rng.shuffle(indices)
        for start in range(0, N, BATCH):
            idx = indices[start:start+BATCH]
            batch = data[idx]
            B = batch.shape[0]
            h = np.zeros((B, HIDDEN_DIM), np.float32)
            hs = np.zeros((context_len, B, HIDDEN_DIM), np.float32)
            xs = np.zeros((context_len, B, EMBED_DIM), np.float32)
            logits_list = []
            for step in range(context_len):
                x = embed[batch[:, step]]
                xs[step] = x
                h = np.tanh(x @ W_xh + h @ W_hh + b_h)
                hs[step] = h
                logits = h @ W_hy + b_y
                logits_list.append(logits)
            grads = [L2 * p.copy() for p in params]
            dh_next = np.zeros((B, HIDDEN_DIM), np.float32)
            for step in reversed(range(context_len)):
                logits = logits_list[step]
                h_t = hs[step]
                x_t = xs[step]
                h_prev = hs[step-1] if step > 0 else np.zeros((B, HIDDEN_DIM), np.float32)
                targets_t = batch[:, step+1]
                logits_max = logits.max(axis=1, keepdims=True)
                exp_logits = np.exp(logits - logits_max)
                probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
                probs[np.arange(B), targets_t] -= 1.0
                dlogits = probs / B
                grads[4] += h_t.T @ dlogits
                grads[5] += dlogits.sum(0)
                dh = dlogits @ W_hy.T + dh_next
                dh_raw = dh * (1 - h_t * h_t)
                grads[3] += dh_raw.sum(0)
                grads[1] += x_t.T @ dh_raw
                grads[2] += h_prev.T @ dh_raw
                grad_embed = dh_raw @ W_xh.T
                np.add.at(grads[0], batch[:, step], grad_embed)
                dh_next = dh_raw @ W_hh.T
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    header = struct.pack("<6i", 0x524E4E, 1, EMBED_DIM, HIDDEN_DIM, vocab, context_len)
    out = header
    for p in params:
        out += p.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x524E4E || hd[1] != 1) { fprintf(stderr, "bad weights\n"); return 3; }
    int embed_dim = hd[2], hidden_dim = hd[3], vocab = hd[4], context_len = hd[5];
    if (vocab != 65 || context_len != 16 || embed_dim != 16 || hidden_dim != 32) {
        fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 24 + 4L * (vocab * embed_dim + embed_dim * hidden_dim + hidden_dim * hidden_dim + hidden_dim + hidden_dim * vocab + vocab);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 6);
    const float *embed = p; p += vocab * embed_dim;
    const float *W_xh = p; p += embed_dim * hidden_dim;
    const float *W_hh = p; p += hidden_dim * hidden_dim;
    const float *b_h = p; p += hidden_dim;
    const float *W_hy = p; p += hidden_dim * vocab;
    const float *b_y = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float h[32], logits[65];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != context_len) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, context_len); return 3; }
        for (int j = 0; j < hidden_dim; j++) h[j] = 0.0f;
        for (int t = 0; t < context_len; t++) {
            unsigned char byte = xi[t];
            const float *e = embed + byte * embed_dim;
            float h_new[32];
            for (int j = 0; j < hidden_dim; j++) {
                float sum = b_h[j];
                for (int k2 = 0; k2 < embed_dim; k2++) sum += e[k2] * W_xh[k2 * hidden_dim + j];
                for (int k2 = 0; k2 < hidden_dim; k2++) sum += h[k2] * W_hh[k2 * hidden_dim + j];
                h_new[j] = tanhf(sum);
            }
            memcpy(h, h_new, sizeof(h));
        }
        for (int c = 0; c < vocab; c++)