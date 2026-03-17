import io
import base64
import torch

def encode_tensor(t: torch.Tensor) -> str:
    """Serializes a PyTorch tensor to base64 encoded string."""
    buffer = io.BytesIO()
    torch.save(t, buffer)
    return base64.b64encode(buffer.getvalue()).decode('utf-8')

def decode_tensor(s: str) -> torch.Tensor:
    """Deserializes a base64 encoded string to PyTorch tensor."""
    b = base64.b64decode(s)
    buffer = io.BytesIO(b)
    return torch.load(buffer, weights_only=True)

def encode_state_dict(state_dict: dict) -> str:
    """Serializes a model state dictionary to base64 encoded string."""
    buffer = io.BytesIO()
    torch.save(state_dict, buffer)
    return base64.b64encode(buffer.getvalue()).decode('utf-8')

def decode_state_dict(s: str) -> dict:
    """Deserializes a base64 encoded string to model state dictionary."""
    b = base64.b64decode(s)
    buffer = io.BytesIO(b)
    return torch.load(buffer, weights_only=True)

def encode_gradients(grads: list[torch.Tensor]) -> str:
    """Serializes a list of gradient tensors to base64 encoded string."""
    buffer = io.BytesIO()
    torch.save(grads, buffer)
    return base64.b64encode(buffer.getvalue()).decode('utf-8')

def decode_gradients(s: str) -> list[torch.Tensor]:
    """Deserializes a base64 encoded string to a list of gradient tensors."""
    b = base64.b64decode(s)
    buffer = io.BytesIO(b)
    return torch.load(buffer, weights_only=True)
