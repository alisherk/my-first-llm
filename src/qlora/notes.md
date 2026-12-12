# QLoRA

QLoRA stands for **Quantized Low-Rank Adaptation**. It combines LoRA with
quantization to reduce the memory needed to fine-tune a model.

## LoRA vs. QLoRA

- **LoRA** keeps the pretrained model's weights frozen and trains small
  low-rank adapter matrices A and B.
- **QLoRA** does the same, but also stores the frozen base weights in a
  lower-precision format, commonly 4-bit. The adapters remain trainable.

Conceptually, a layer still combines the base output and the adapter update:

```text
output = quantized base layer(input) + (alpha / rank) * B(A(input))
```

The base weights are frozen; gradients pass through the base computation to
train the adapters. Quantized weights may be converted to a higher-precision
format for computation, depending on the implementation.

## Rank vs. precision

These are different ways to save memory:

- **Rank**, such as 4 or 8, controls the size and expressiveness of the
  adapter's update.
- **Precision**, such as 4-bit, controls how the base weights are represented.
  Quantization approximates those weights, which can affect model quality.

QLoRA still needs memory for activations, adapters, and optimizer state, so it
does not guarantee that any model will fit on any hardware. The original
QLoRA method also uses techniques such as NF4 quantization and double
quantization to reduce memory use.
