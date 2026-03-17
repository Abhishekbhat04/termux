# config.py — shared configuration for controller and workers

# Networking
CONTROLLER_HOST = "0.0.0.0"
CONTROLLER_PORT = 8000

def get_controller_url(ip: str = "127.0.0.1", port: int = 8000) -> str:
    return f"http://{ip}:{port}"

import torch
DEVICE = "cpu"  # Workers may be CPU-only

# Training hyperparameters
LEARNING_RATE = 0.001   # Adam default — matches normal_mnist.py
MAX_STALENESS = 10      # Max version gap before a gradient update is dropped
STEPS_PER_TASK = 500    # Steps worker performs per round
BATCH_SIZE = 64         # Mini-batch size used in both controller and trainer
TARGET_EPOCHS = 5      # Training duration (matches normal_mnist.py baseline)
TRAIN_DATASET_SIZE = 60000  # MNIST training set size
