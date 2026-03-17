import torch.nn as nn

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 10, kernel_size=5),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(5760, 10)  # 24x24*10 = 5760
        )

    def forward(self, x):
        return self.net(x)

if __name__ == "__main__":
    import torch
    x = torch.randn(1, 1, 28, 28)
    model = SimpleCNN()
    y = model(x)
    print(y.shape)
