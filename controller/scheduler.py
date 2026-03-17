from common.config import STEPS_PER_TASK

class WorkerStats:
    def __init__(self, worker_id: str, cpu_cores: int, ram: int, device_type: str):
        self.worker_id = worker_id
        self.cpu_cores = cpu_cores
        self.ram = ram
        self.device_type = device_type
        self.samples_per_second: float = 0.0
        self.bandwidth: float = 0.0

class Scheduler:
    def __init__(self):
        self.workers: dict[str, WorkerStats] = {}

    def register_worker(self, worker_id: str, cpu_cores: int, ram: int, device_type: str):
        self.workers[worker_id] = WorkerStats(worker_id, cpu_cores, ram, device_type)

    def update_worker_stats(self, worker_id: str, samples_per_sec: float, bandwidth: float):
        if worker_id in self.workers:
            self.workers[worker_id].samples_per_second = samples_per_sec
            self.workers[worker_id].bandwidth = bandwidth

    def compute_optimal_steps(self, worker_id: str, grad_size_bytes: float) -> int:
        """Returns fixed step count from config — balances efficiency vs. staleness."""
        return STEPS_PER_TASK
