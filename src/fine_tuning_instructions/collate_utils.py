import torch


def collate(
    batch: list[tuple[list[int], list[int]]],
    pad_token_id=50256,
    ignore_index=-100,
    allow_max_length=None,
    mask_instructions=True,
    device="cpu",
):
    batch_max_len = max(
        len(instruction) + len(output) + 1 for instruction, output in batch
    )

    inputs_lst, targets_lst = [], []

    for instruction, output in batch:
        input_len = len(instruction)
        output_len = len(output)
        total_len = input_len + output_len + 1

        total_inputs = instruction + output + [pad_token_id]
        padded = total_inputs + [pad_token_id] * (batch_max_len - total_len)

        inputs = torch.tensor(padded[:-1], device=device)
        targets = torch.tensor(padded[1:], device=device)

        if mask_instructions:
            targets[: input_len - 1] = ignore_index

        mask = targets == pad_token_id
        indices = torch.nonzero(mask, as_tuple=True)[0]
        if indices.numel() > 0:
            targets[indices[1:]] = ignore_index

        if allow_max_length is not None:
            inputs = inputs[:allow_max_length]
            targets = targets[:allow_max_length]

        if not (targets != ignore_index).any():
            raise ValueError(
                "Instruction exceeds the maximum length; no response targets remain"
            )

        inputs_lst.append(inputs)
        targets_lst.append(targets)

    return torch.stack(inputs_lst), torch.stack(targets_lst)
