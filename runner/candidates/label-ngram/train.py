import json, math, struct, sys

import numpy as np

# deterministic, single-threaded, stdlib + numpy only
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def pack_ngram(ngram):
    """ngram: tuple of ints (class indices 0..64), length 1..max_order.
       Returns uint64 key: (length << 56) | (b0 << 48) | (b1 << 40) | ..."""
    L = len(ngram)
    key = (L & 0xFF) << 56
    for idx, b in enumerate(ngram):
        key |= (b & 0xFF) << (48 - 8 * idx)
    return key

def main():
    card = json.load(open(sys.argv[1]))
    C = card["classes"]          # 65
    d = card["input"]["bytes"]   # 16
    class_chars = card["class_chars"]
    # map raw byte -> class index
    byte_to_class = [-1] * 256
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx

    # read training data
    X_raw = records(sys.argv[2])   # list of 16 raw bytes
    y_raw = records(sys.argv[3])   # list of 1 byte (class index)
    assert all(len(x) == d for x in X_raw)
    assert all(len(yy) == 1 for yy in y_raw)

    # convert contexts to class indices
    sequences = []
    for x, yy in zip(X_raw, y_raw):
        ctx = tuple(byte_to_class[b] for b in x)
        target = yy[0]
        sequences.append(ctx + (target,))

    n = len(sequences)
    split = int(0.8 * n)
    train_seqs = sequences[:split]
    tune_seqs  = sequences[split:]

    # hyperparameter grid
    best_acc = -1.0
    best_params = None

    for max_order in (3, 4, 5):
        for alpha in (0.1, 0.5, 1.0):
            # equal interpolation weights
            lambdas = [1.0 / max_order] * max_order

            # count n-grams on train_seqs
            counts = {}
            total_chars = 0
            for seq in train_seqs:
                L = len(seq)
                for i in range(L):
                    for k in range(1, max_order + 1):
                        if i + k <= L:
                            ngram = seq[i:i+k]
                            key = pack_ngram(ngram)
                            counts[key] = counts.get(key, 0) + 1
                            if k == 1:
                                total_chars += 1

            # evaluate on tune_seqs
            correct = 0
            for seq in tune_seqs:
                ctx = seq[:d]
                target = seq[d]
                scores = np.zeros(C, dtype=np.float32)
                for order in range(1, max_order + 1):
                    lam = lambdas[order - 1]
                    if order == 1:
                        count_ctx = total_chars
                    else:
                        suffix = ctx[-(order-1):]
                        ctx_key = pack_ngram(suffix)
                        count_ctx = counts.get(ctx_key, 0)
                        if count_ctx == 0:
                            continue
                    for c in range(C):
                        if order == 1:
                            ngram_key = pack_ngram((c,))
                        else:
                            ngram_key = pack_ngram(suffix + (c,))
                        count_ngram = counts.get(ngram_key, 0)
                        prob = (count_ngram + alpha) / (count_ctx + alpha * C)
                        scores[c] += lam * prob
                pred = int(np.argmax(scores))
                if pred == target:
                    correct += 1
            acc = correct / len(tune_seqs)
            if acc > best_acc:
                best_acc = acc
                best_params = (max_order, alpha, lambdas)

    # retrain on full data with best params
    max_order, alpha, lambdas = best_params
    counts = {}
    total_chars = 0
    for seq in sequences:
        L = len(seq)
        for i in range(L):
            for k in range(1, max_order + 1):
                if i + k <= L:
                    ngram = seq[i:i+k]
                    key = pack_ngram(ngram)
                    counts[key] = counts.get(key, 0) + 1
                    if k == 1:
                        total_chars += 1

    # prepare entries for orders >=2
    entries = []
    for key, cnt in counts.items():
        L = key >> 56
        if L >= 2:
            entries.append((key, cnt))
    entries.sort(key=lambda x: x[0])

    # write weights.bin
    # header: magic(u32), max_order(u32), alpha(f32), lambdas[max_order](f32),
    #         total_chars(u64), num_entries(u32), one_gram_counts[65](u32),
    #         then entries: key(u64), count(u32)
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<II", 0x4E47524D, max_order))   # 'NGRM'
        f.write(struct.pack("<f", alpha))
        for lam in lambdas:
            f.write(struct.pack("<f", lam))
        f.write(struct.pack("<Q", total_chars))
        f.write(struct.pack("<I", len(entries)))
        # one-gram counts in class order 0..64
        one_gram = [counts.get(pack_ngram((c,)), 0) for c in range(C)]
        f.write(struct.pack("<" + "I"*C, *one_gram))
        for key, cnt in entries:
            f.write(struct.pack("<QI", key, cnt))

if __name__ == "__main__":
    main()
