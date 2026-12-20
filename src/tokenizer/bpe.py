# byte pair algorithm (BPE) example
def get_stats(ids: list[int]):
    counts = {}
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge_pair(ids: list[int], pair: tuple[int, int], new_token: int):
    i = 0
    merged = []
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            merged.append(new_token)
            i += 2
        else:
            merged.append(ids[i])
            i += 1
    return merged


def train(text: str, num_merges: int):
    tokens = list(text.encode("utf-8"))
    merges = {}
    #merges would look like {(101, 32): 256, (105, 110): 257}

    # vocab maps token ids to their byte representation
    vocab = {idx: bytes([idx]) for idx in range(256)}

    for i in range(num_merges):
        stats = get_stats(tokens)
        if not stats:
            break

        pair = max(stats, key=stats.get)          # most frequent pair
        new_id = 256 + i # new token id for the merged pair
        tokens = merge_pair(tokens, pair, new_id)
        merges[pair] = new_id
        vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]

    return merges, vocab

text = "welcome to byte pair algorithm welcome. Come commander"

merges, vocab = train(text, num_merges=50)

def decode(tokens: list[int]):
    data = b"".join(vocab[token] for token in tokens)
    return  data.decode("utf-8", errors="replace")

def encode(text: str):
    tokens = list(text.encode("utf-8"))
    while len(tokens) >= 2:
        stats = get_stats(tokens)
        # among the pairs present, pick the one learned earliest (lowest merge id)
        pair = min(stats, key=lambda p: merges.get(p, float("inf")))
        if pair not in merges:
            break                                 # nothing left to merge
        tokens = merge_pair(tokens, pair, merges[pair])
    return tokens


tokns = encode("hi")
print(tokns)
decoded_text = decode(tokns)
print(decoded_text)
