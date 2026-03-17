import threading
import torch
from torchvision import datasets, transforms

class MNISTDataset:
    def __init__(self, data_dir="./data", batch_size=32):
        self.batch_size = batch_size
        self._lock = threading.Lock()

        transform = transforms.Compose([transforms.ToTensor()])
        train_ds = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
        test_ds  = datasets.MNIST(data_dir, train=False, download=True, transform=transform)

        # Pre-load everything into memory as tensors — avoids per-request DataLoader overhead
        # The dataset already applies the transform, so iterating yields tensors directly.
        print("[dataset] Pre-loading MNIST into memory...")
        self._train_data   = torch.stack([img for img, _ in train_ds])
        self._train_labels = torch.tensor([label for _, label in train_ds])
        self._test_data    = torch.stack([img for img, _ in test_ds])
        self._test_labels  = torch.tensor([label for _, label in test_ds])

        # Shuffle once at startup
        perm = torch.randperm(len(self._train_data))
        self._train_data   = self._train_data[perm]
        self._train_labels = self._train_labels[perm]

        self._data_idx = 0
        print(f"[dataset] Ready. {len(self._train_data)} training, {len(self._test_data)} test samples.")

    def get_batch(self, size: int):
        """Thread-safe batch fetch with wrap-around — never silently truncates."""
        with self._lock:
            n = len(self._train_data)
            data_parts, label_parts = [], []
            remaining = size

            while remaining > 0:
                start = self._data_idx
                end   = min(start + remaining, n)
                chunk = end - start

                data_parts.append(self._train_data[start:end])
                label_parts.append(self._train_labels[start:end])
                remaining -= chunk
                self._data_idx = end

                # Wrap around and reshuffle when we exhaust the dataset
                if self._data_idx >= n:
                    perm = torch.randperm(n)
                    self._train_data   = self._train_data[perm]
                    self._train_labels = self._train_labels[perm]
                    self._data_idx = 0

            return torch.cat(data_parts), torch.cat(label_parts)

    def get_test_loader(self, batch_size: int = 1000):
        """Returns (data, labels) tensor pair for evaluation — no DataLoader needed."""
        return list(zip(
            self._test_data.split(batch_size),
            self._test_labels.split(batch_size)
        ))
