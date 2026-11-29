import torch


class Gelu(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor):
        return (
            0.5
            * x
            * (
                1
                + torch.tanh(
                    torch.sqrt(torch.tensor(2 / torch.pi)) * (x + 0.044715 * x**3)
                )
            )
        )

class FeedForwardNetwork(torch.nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        activation_func = Gelu()

        self.layers = torch.nn.Sequential(
            torch.nn.Linear(config["emb_dim"], 4 * config["emb_dim"]),
            activation_func,
            torch.nn.Linear(4 * config["emb_dim"], config["emb_dim"]),
        )

    def forward(self, x: torch.Tensor):
        return self.layers(x)