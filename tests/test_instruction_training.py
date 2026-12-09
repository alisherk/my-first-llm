import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import tiktoken
import torch
from torch.utils.data import DataLoader

from src.fine_tuning_instructions.prep_data2 import InstructionDataset, collate
from src.model.main import LLM
from src.training.train_utils import train_model


class InstructionTrainingTests(unittest.TestCase):
    def test_collate_masks_instruction_and_padding_but_keeps_eos(self):
        inputs, targets = collate([([10, 11], [12, 13]), ([20], [21])])
        self.assertEqual(inputs.tolist(), [[10, 11, 12, 13], [20, 21, 50256, 50256]])
        self.assertEqual(targets.tolist(), [[-100, 12, 13, 50256], [21, 50256, -100, -100]])

    def test_truncation_cannot_remove_all_response_targets(self):
        with self.assertRaisesRegex(ValueError, "no response targets"):
            collate([([10, 11, 12], [13])], allow_max_length=1)

    def test_training_and_checkpoint_round_trip(self):
        torch.manual_seed(1)
        config = {
            "vocab_size": 50257,
            "context_length": 64,
            "emb_dim": 8,
            "n_heads": 2,
            "n_layers": 1,
            "drop_rate": 0.0,
            "qkv_bias": True,
        }
        tokenizer = tiktoken.get_encoding("gpt2")
        dataset = InstructionDataset(
            [{"instruction": "Say hello", "input": "", "output": "Hello"}],
            tokenizer,
        )
        loader = DataLoader(dataset, batch_size=1, collate_fn=collate)
        model = LLM(config)
        before = model.out_head.weight.detach().clone()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.00005)
        with patch("src.training.train_utils.generate_and_print_sample"):
            train_losses, val_losses, _ = train_model(
                model, loader, loader, optimizer, torch.device("cpu"),
                num_epochs=1, eval_freq=1, eval_iter=1,
                start_context="Say hello", tokenizer=tokenizer,
                initial_lr=0.00005, peak_lr=0.00005, warmup_steps=0,
            )
        self.assertTrue(torch.isfinite(torch.tensor(train_losses + val_losses)).all())
        self.assertFalse(torch.equal(before, model.out_head.weight))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.pth"
            torch.save(model.state_dict(), path)
            reloaded = LLM(config)
            reloaded.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            self.assertTrue(torch.equal(model.out_head.weight, reloaded.out_head.weight))


if __name__ == "__main__":
    unittest.main()
