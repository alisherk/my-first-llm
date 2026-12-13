"""Educational implementation of an NF4-quantized linear layer with LoRA.

Flatten and divide the base weights into blocks of 64.

Scale each block.

Approximate every normalized weight with one of 16 NF4 levels.

Store each weight as a 4-bit index.

Pack two indices into every byte.

Keep the bias unchanged in floating point.

64 weight values = 64 4-bit indices = 32 bytes

Shapes in this module:

* ``base_layer.weight`` has shape ``(out_features, in_features)``.
* ``inputs`` has shape ``(..., in_features)``.
* The reconstructed weight has shape ``(out_features, in_features)``.
* ``forward()`` returns shape ``(..., out_features)``.
"""

import torch
import torch.nn.functional as F
from torch import nn

from src.lora.lora import LoRaAdapter


class NF4Linear(nn.Module):
    """Recreate a linear layer from blockwise, 4-bit NF4 weights.
    Quantization happens once in ``__init__``.  The original weight tensor is
    detached, so it is not used by an optimizer and no training graph is kept.
    """

    def __init__(self, base_layer: nn.Linear, block_size: int = 64) -> None:
        """Validate the source layer and quantize its weight matrix.

        Args:
            base_layer: A standard PyTorch linear layer to replace.
            block_size: Number of weight values that share one scale.  It must
                be positive and even because 4-bit values are packed in pairs.
        """
        super().__init__()
        if block_size <= 0 or block_size % 2:
            raise ValueError("block_size must be a positive even number")
        
        if not torch.isfinite(base_layer.weight).all():
            raise ValueError("base layer weights must be finite")

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.block_size = block_size

        # NF4 vocabulary: these 16 possible values form the complete 4-bit
        # codebook.  A value such as index 7 represents 0.0, while indices
        # 0 and 15 represent -1.0 and 1.0.  "4-bit" means a weight stores one
        # of only 16 possibilities (2**4), rather than a 32-bit or 16-bit float.
        # The levels are nonuniform and denser near zero, which approximates
        # the distribution of typical neural-network weights better than evenly
        # spaced values.  "Normalized" below means the selected level is then
        # multiplied by that block's scale to reconstruct the real weight.
        levels = torch.tensor(
            [
                -1.0, -0.6961928, -0.5250731, -0.3949175,
                -0.2844414, -0.1847734, -0.0910500, 0.0,
                0.0795803, 0.1609302, 0.2461123, 0.3379152,
                0.4407098, 0.5626170, 0.7229568, 1.0,
            ],
            device=base_layer.weight.device,
        )

        # Flatten the matrix so quantization can operate on blocks without
        # treating row boundaries specially.  detach() prevents autograd from
        # retaining the original weight; float() creates a stable quantization
        # input even if the base layer used a low-precision dtype.
        weights = base_layer.weight.detach().float().reshape(-1)

        # A tensor length is not necessarily divisible by block_size.  Padding
        # makes each block full-size; the pad is removed again in forward().
        padding = (-weights.numel()) % block_size
        blocks = F.pad(weights, (0, padding)).reshape(-1, block_size)

        # Each block has one absolute scale.  Dividing by it gives normalized
        # values approximately in [-1, 1].  tiny prevents division by zero for
        # an all-zero block while retaining it as an all-zero reconstruction.
        scales = blocks.abs().amax(dim=1)
        normalized = blocks / scales.clamp_min(torch.finfo(blocks.dtype).tiny)[:, None]

        # Midpoints between neighboring NF4 levels are nearest-code boundaries.
        # bucketize maps every normalized value to the index of the level that
        # lies on the nearest side of those boundaries.
        boundaries = (levels[:-1] + levels[1:]) / 2
        indices = torch.bucketize(normalized.contiguous(), boundaries).to(torch.uint8)
        indices = indices.reshape(-1)

        # Pack pairs of 4-bit indices into one byte.  The even element occupies
        # the low nibble and the odd element occupies the high nibble.
        packed = indices[0::2] | (indices[1::2] << 4)
        self.register_buffer("packed_weight", packed)
        self.register_buffer("scales", scales)
        self.register_buffer("levels", levels)

        # Bias is not part of the quantized weight matrix, so preserve it
        # separately.  It is cloned and frozen for the same reason as the weight.
        bias = base_layer.bias.detach().clone() if base_layer.bias is not None else None
        self.register_buffer("bias", bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Dequantize on demand and perform the linear transformation.

        Dequantization is necessary because PyTorch linear operations require
        floating-point weight tensors.  This implementation reconstructs the
        full weight temporarily for each forward pass; it does not train the
        quantized storage.
        """

        # Unpack one byte into two 4-bit index values.  low/high order is
        # reversed here from packing: low came from an even index and high from
        # an odd index, exactly restoring the original flattened index order.
        low = self.packed_weight & 0x0F
        high = self.packed_weight >> 4
        indices = torch.stack((low, high), dim=-1).reshape(-1).long()

        # Convert indices to NF4 levels, then restore each block's scale.
        blocks = self.levels[indices].reshape(-1, self.block_size)

        # Reconstruct a dequantized weight tensor in memory.  This is
        # approximate: levels are the 16 fixed NF4 values and scales restore
        # the magnitude of each 64-weight block.  The product is not converted
        # back into packed storage; it is a temporary floating-point tensor
        # used only to calculate this layer's output.
        weights = (blocks * self.scales[:, None]).reshape(-1)

        # Remove padded values and restore the original 2-D weight shape.
        weights = weights[: self.out_features * self.in_features]
        weights = weights.reshape(self.out_features, self.in_features).to(inputs.dtype)

        # Match the bias and weight dtype so F.linear can combine them safely.
        bias = self.bias.to(inputs.dtype) if self.bias is not None else None
        return F.linear(inputs, weights, bias)


class QLoRaAdapter(LoRaAdapter):
    """Combine a frozen NF4 base layer with trainable low-rank matrices.

    ``LoRaAdapter.__init__`` first freezes and wraps ``base_layer``.  This
    class then replaces that base with ``NF4Linear``, preserving the LoRA A/B
    matrices created by the parent.  Conceptually the result is:

    ``output = quantized_base(inputs) + scaling * LoRA_B(LoRA_A(inputs))``

    The quantized base stores the original model knowledge; training only
    adjusts LoRA A and LoRA B.  Because LoRA B starts at zero, training starts
    with no adapter-induced change to the base output.
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int,
        alpha: float,
        dropout: float = 0.0,
    ) -> None:
        """Create the LoRA matrices and quantize the original linear weight.

        Args:
            base_layer: Original linear layer whose weight is frozen and NF4
                quantized.
            rank: Inner dimension of the low-rank update.  Smaller ranks use
                fewer parameters but can represent less adapter variation.
            alpha: LoRA scaling coefficient used before dividing by ``rank``.
            dropout: Dropout probability applied to LoRA inputs during training.
        """
        super().__init__(base_layer, rank, alpha, dropout)
        self.base_layer = NF4Linear(base_layer)
