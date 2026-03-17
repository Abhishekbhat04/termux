import time
import asyncio
import threading
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from .model import SimpleCNN
from .dataset import MNISTDataset
from .scheduler import Scheduler
from common.config import (
    LEARNING_RATE, MAX_STALENESS, STEPS_PER_TASK, BATCH_SIZE,
    TARGET_EPOCHS, TRAIN_DATASET_SIZE
)
from common.serialization import (
    encode_state_dict,
    encode_tensor,
    decode_gradients
)

app = FastAPI(title="Distributed DL Controller")

DEVICE = "cpu"
model = SimpleCNN().to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
global_version = 0

# Track cumulative samples to compute epoch progress
total_samples_seen = 0
TARGET_SAMPLES = TARGET_EPOCHS * TRAIN_DATASET_SIZE  # 5 * 60,000 = 300,000

# Lock to prevent concurrent gradient updates corrupting model weights
gradient_lock = asyncio.Lock()

pbar = tqdm(
    total=TARGET_EPOCHS,
    desc="Training (Acc: 0.00%) | Epoch",
    unit="epoch",
    dynamic_ncols=True,
    bar_format="{l_bar}{bar}| {n:.2f}/{total} epochs [{elapsed}<{remaining}]"
)
_last_epoch_floor = 0  # tracks how many full epochs we've ticked on the pbar

scheduler = Scheduler()
dataset = MNISTDataset(batch_size=32)

class RegisterRequest(BaseModel):
    worker_id: str
    cpu_cores: int
    ram: int
    device_type: str

class SendGradientsRequest(BaseModel):
    worker_id: str
    gradients: str  # Base64 encoded list of tensors
    model_version: int
    samples_processed: int  # How many samples this task covered

@app.post("/register")
async def register_worker(req: RegisterRequest):
    scheduler.register_worker(req.worker_id, req.cpu_cores, req.ram, req.device_type)
    print(f"Worker {req.worker_id} registered. type: {req.device_type}")
    return {"status": "success", "message": f"Worker {req.worker_id} registered."}

@app.get("/get_task")
async def get_task(worker_id: str, samples_per_sec: float = 0.0, bandwidth: float = 0.0):
    if total_samples_seen >= TARGET_SAMPLES:
        raise HTTPException(status_code=400, detail="Training complete")

    # Auto-register unknown workers instead of hard-failing
    if worker_id not in scheduler.workers:
        scheduler.register_worker(worker_id, cpu_cores=1, ram=4096, device_type="unknown")

    if samples_per_sec > 0 and bandwidth > 0:
        scheduler.update_worker_stats(worker_id, samples_per_sec, bandwidth)

    k = scheduler.compute_optimal_steps(worker_id, 0)
    k = max(STEPS_PER_TASK, k)
    data, labels = dataset.get_batch(k * BATCH_SIZE)

    return {
        "model_state": encode_state_dict(model.state_dict()),
        "data": encode_tensor(data),
        "labels": encode_tensor(labels),
        "steps": k,
        "model_version": global_version
    }

def _evaluate_model() -> float:
    """Run evaluation synchronously — called from thread pool."""
    model.eval()
    test_loader = dataset.get_test_loader()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            outputs = model(data)
            predicted = torch.argmax(outputs.data, dim=1)
            total += target.size(0)
            correct += int((predicted == target).sum().item())
    model.train()
    return 100.0 * correct / max(total, 1)

@app.post("/send_gradients")
async def send_gradients(req: SendGradientsRequest):
    global global_version, total_samples_seen

    if total_samples_seen >= TARGET_SAMPLES:
        return {"status": "dropped", "reason": "training complete"}

    staleness = global_version - req.model_version
    if staleness > MAX_STALENESS:
        return {"status": "dropped", "reason": f"stale (staleness={staleness})"}

    try:
        grads = decode_gradients(req.gradients)
    except Exception:
        raise HTTPException(status_code=400, detail="Failed to decode gradients")

    asyncio.create_task(apply_gradients(grads, req.samples_processed))

    return {"status": "success", "message": "Gradients accepted", "current_version": global_version}

async def apply_gradients(grads, samples_in_task: int):
    global global_version, total_samples_seen, _last_epoch_floor

    async with gradient_lock:
        optimizer.zero_grad()
        for param, grad in zip(model.parameters(), grads):
            param.grad = grad.to(DEVICE)
        optimizer.step()
        global_version += 1

        total_samples_seen += samples_in_task
        current_epoch = total_samples_seen / TRAIN_DATASET_SIZE

        # Advance the progress bar by however many epoch-fractions just completed
        epoch_delta = current_epoch - _last_epoch_floor
        if epoch_delta > 0:
            pbar.update(epoch_delta)
            _last_epoch_floor = current_epoch

        # Evaluate once per epoch (every TRAIN_DATASET_SIZE samples)
        completed_epochs = int(current_epoch)
        last_completed = int((total_samples_seen - samples_in_task) / TRAIN_DATASET_SIZE)
        if completed_epochs > last_completed or total_samples_seen >= TARGET_SAMPLES:
            loop = asyncio.get_running_loop()
            acc = await loop.run_in_executor(None, lambda: _evaluate_model())
            epoch_display = min(completed_epochs, TARGET_EPOCHS)
            pbar.set_description(f"Training (Acc: {acc:.2f}%) | Epoch {epoch_display}/{TARGET_EPOCHS}")
            print(f"\n[epoch {epoch_display}/{TARGET_EPOCHS}] Acc: {acc:.2f}%  samples: {total_samples_seen}")

        if total_samples_seen >= TARGET_SAMPLES:
            pbar.close()
            loop = asyncio.get_running_loop()
            acc = await loop.run_in_executor(None, lambda: _evaluate_model())
            print(f"\n[+] Training complete. Final Accuracy: {acc:.2f}%  ({total_samples_seen} samples / {TARGET_EPOCHS} epochs)")
