# What is tokenization?
Tokenization is the process of breaking down text into smaller units called tokens. These tokens can be words, subwords, or characters, depending on the tokenization strategy used. Tokenization is a crucial step in natural language processing (NLP) as it allows models to understand and process text efficiently. We can also convert tokens back into the original text through a process called detokenization.

## What are UTF-8, UTF-16, and UTF-32?
UTF-8, UTF-16, and UTF-32 are character encoding schemes used to represent text in computers. They define how characters are stored as bytes.

- **UTF-8**: Uses 1 to 4 bytes per character. It is backward compatible with ASCII and is widely used on the web.
- **UTF-16**: Uses 2 or 4 bytes per character. It is commonly used in many operating systems and programming environments.
- **UTF-32**: Uses 4 bytes per character. It provides a fixed-length encoding, making it simple but less memory-efficient.

## Why feeding byte string from UTF-8 is not great for transformers?
But it is usually not ideal for standard LLMs unless the model was specifically designed for byte-level input, as it can lead to inefficiencies and a lack of semantic understanding. Because LLMs have been trained on tokenized text rather than raw byte strings, feeding them byte strings can result in suboptimal performance.

## What is Byte Pair Encoding Algorithm?
Byte Pair Encoding (BPE) is a subword tokenization algorithm used to efficiently represent text. It works by iteratively merging the most frequent pairs of characters or subwords in a corpus until a desired vocabulary size is reached. BPE helps in handling rare words and out-of-vocabulary words by breaking them into smaller, more frequent subword units.

How it works:
Suppose we have a string like so 
aaabdaaabac
Step 1: Count the frequency of each pair of characters:
```
aa: 2
ab: 3
bd: 1
da: 1
ac: 1
```
Step 2: Merge the most frequent pair "ab" -> "X" (where X is a new subword):
```
aaXdaaXac
```
Step 3: Count the frequency of each pair again:
```
aa: 2
aX: 2
Xd: 1
da: 1
ac: 1
```
Step 4: Merge the most frequent pair "aa" -> "Y" (where Y is a new subword):
```
YXdYXc
```
Step 5: Count the frequency of each pair again:
```
Y: 2
YX: 1
Xd: 1
da: 1
c: 1
```
...etc

## Special Tokens
Special tokens are tokens that have a specific meaning in the tokenization process. They are used to represent things like the beginning of a sentence, the end of a sentence, padding, unknown words, etc.

'<|endoftext|>' is a special token used to indicate the end of a text sequence.
Language models often use special tokens to handle various aspects of text processing, such as indicating the start or end of a sequence, padding, or representing unknown words.

unknown token: '<|unk|>' is a special token used to represent words that are not in the model's vocabulary.

## What is SentencePiece
SentencePiece is a text tokenizer and detokenizer mainly used for neural network-based text generation models. It treats the input text as a sequence of Unicode characters and uses subword units to tokenize the text. SentencePiece can handle languages with large vocabularies and is particularly useful for training language models on multilingual corpora. It supports both Byte Pair Encoding (BPE) and Unigram Language Model tokenization algorithms.