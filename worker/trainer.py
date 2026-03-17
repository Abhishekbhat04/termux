import torch
import torch.nn as nn

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 10, kernel_size=5),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(5760, 10)
        )

    def forward(self, x):
        return self.net(x)

class Trainer:
    def __init__(self, model_state_dict: dict):
        self.model = SimpleCNN()
        self.model.load_state_dict(model_state_dict)
        self.criterion = nn.CrossEntropyLoss()

    def train_steps(self, data: torch.Tensor, labels: torch.Tensor, steps: int):
        self.model.train()
        batch_size = 64  # must match controller

        # Shuffle received data for better gradient diversity
        perm = torch.randperm(len(data))
        data   = data[perm]
        labels = labels[perm]

        self.model.zero_grad()
        valid_steps = 0

        for step in range(steps):
            start = step * batch_size
            end   = start + batch_size
            if start >= len(data):
                break
            batch_data   = data[start:end]
            batch_labels = labels[start:end]
            if len(batch_data) == 0:
                break

            outputs = self.model(batch_data)
            loss    = self.criterion(outputs, batch_labels)
            loss.backward()  # accumulate gradients
            valid_steps += 1

        # Normalise accumulated gradients by actual number of steps run
        if valid_steps > 1:
            for param in self.model.parameters():
                if param.grad is not None:
                    param.grad /= valid_steps

        grads = []
        for param in self.model.parameters():
            grads.append(param.grad.clone() if param.grad is not None else torch.zeros_like(param))

        return grads
