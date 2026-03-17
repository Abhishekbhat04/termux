# Distributed Deep Learning Framework

A time-bound opportunistic distributed deep learning framework designed to accelerate PyTorch model training using idle personal devices (laptops and smartphones). 

It uses a central controller (parameter server) running FastAPI and allows heterogeneous workers to join and leave dynamically, fetching tasks and executing local training asynchronously.

## Architecture

1. **Controller**: Maintains a PyTorch CNN model and the MNIST dataset. Distributes tasks (model weights + data batches) and asynchronously updates the global model when gradients are returned.
2. **Worker**: Requests tasks from the controller, trains locally for `k` steps based on device capabilities (CPU/RAM/Bandwidth), and sends accumulated gradients back to the controller.

Workers can run on laptops or on Android phones using Termux.

## Setup Instructions

### Pre-requisites
- Python 3.10+
- `pip` package manager

### Installation

Clone the repository and install the required dependencies on both the Controller and Worker nodes:

```bash
pip install -r requirements.txt
```

*(For Termux on Android, run `pkg update`, `pkg install python`, and `pip install torch torchvision fastapi requests`)*

## Running the System

### 1. Start the Controller Server
The controller manages the global model and dataset. Start it with Uvicorn:

```bash
cd distributed-dl
uvicorn controller.controller:app --host 0.0.0.0 --port 8000
```

*(By default, this will download the MNIST dataset into `./data` and serve the HTTP API on port 8000)*

### 2. Start a Worker
You can start one or multiple workers on any device that can reach the controller's IP address. If testing locally, just use `worker/worker.py` out of the box.

If running on a different device, ensure that you provide the IP address using the `--controller-ip` argument. You can also specify the port with `--controller-port` (default is 8000).

```bash
cd distributed-dl
python worker/worker.py --controller-ip <CONTROLLER_IP>
```

The worker will:
1. Register itself (`POST /register`)
2. Continually fetch training tasks (`GET /get_task`)
3. Compute gradients over given batches locally
4. Send async gradients (`POST /send_gradients`)

## Features implemented
- **Time-Bounded computation**: Controller estimates the number of local steps `k` based on worker compute and bandwidth capabilities.
- **Asynchronous SGD**: Gradients are applied as they arrive (`w = w - lr * gradient`), avoiding synchronization barriers. Staleness dropping is enabled.
- **Dynamic Workers**: Workers can join or fail at any time without blocking the global training loop.
