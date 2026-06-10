import numpy as np
import torch

from mahjong_ai.features import MAX_TARGET_VALUE


class PrioritizedReplayBuffer:
    """GPU-friendly prioritized replay buffer for scalar value targets."""

    def __init__(self, capacity, alpha=0.6, beta=0.4, device=None):
        self.capacity = int(capacity)
        self.alpha = alpha
        self.beta = beta
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.inputs = torch.zeros((self.capacity, 69), dtype=torch.float32, device=self.device)
        self.targets = torch.zeros(self.capacity, dtype=torch.float32, device=self.device)
        self.priorities = torch.zeros(self.capacity, dtype=torch.float32, device=self.device)
        self.size = 0
        self.pos = 0
        self.max_priority = 1.0

    def add(self, input_vec, target_value, error=None):
        priority = self.max_priority if error is None else (abs(float(error)) + 1e-6) ** self.alpha
        target_value = float(np.clip(target_value, -MAX_TARGET_VALUE, MAX_TARGET_VALUE))

        self.inputs[self.pos] = torch.as_tensor(input_vec, dtype=torch.float32, device=self.device)
        self.targets[self.pos] = target_value
        self.priorities[self.pos] = priority

        self.max_priority = max(self.max_priority, float(priority))
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def add_many(self, input_vecs, target_values, errors=None):
        input_vecs = np.asarray(input_vecs, dtype=np.float32)
        target_values = np.asarray(target_values, dtype=np.float32).reshape(-1)
        if len(input_vecs) != len(target_values):
            raise ValueError("input and target batch sizes do not match")
        if len(input_vecs) == 0:
            return

        if len(input_vecs) > self.capacity:
            input_vecs = input_vecs[-self.capacity :]
            target_values = target_values[-self.capacity :]
            if errors is not None:
                errors = np.asarray(errors, dtype=np.float32).reshape(-1)[-self.capacity :]

        target_values = np.clip(target_values, -MAX_TARGET_VALUE, MAX_TARGET_VALUE)
        if errors is None:
            priorities = np.full(len(input_vecs), self.max_priority, dtype=np.float32)
        else:
            errors = np.asarray(errors, dtype=np.float32).reshape(-1)
            if len(errors) != len(input_vecs):
                raise ValueError("input and error batch sizes do not match")
            priorities = (np.abs(errors) + 1e-6) ** self.alpha

        cursor = 0
        while cursor < len(input_vecs):
            span = min(self.capacity - self.pos, len(input_vecs) - cursor)
            dst = slice(self.pos, self.pos + span)
            src = slice(cursor, cursor + span)
            self.inputs[dst] = torch.as_tensor(input_vecs[src], dtype=torch.float32, device=self.device)
            self.targets[dst] = torch.as_tensor(target_values[src], dtype=torch.float32, device=self.device)
            self.priorities[dst] = torch.as_tensor(priorities[src], dtype=torch.float32, device=self.device)

            self.pos = (self.pos + span) % self.capacity
            self.size = min(self.size + span, self.capacity)
            cursor += span

        self.max_priority = max(self.max_priority, float(np.max(priorities)))

    def sample(self, batch_size):
        if self.size < batch_size:
            raise ValueError("not enough entries to sample")

        priorities = self.priorities[: self.size]
        total = priorities.sum()
        if total <= 0:
            indices = torch.randint(self.size, (batch_size,), device=self.device)
            probs = torch.full((batch_size,), 1.0 / self.size, device=self.device)
        else:
            all_probs = priorities / total
            indices = torch.multinomial(all_probs, batch_size, replacement=True)
            probs = all_probs[indices]

        weights = (self.size * probs).clamp_min(1e-8).pow(-self.beta)
        weights = weights / weights.max().clamp_min(1e-8)
        return (self.inputs[indices], self.targets[indices]), indices, weights

    def update_priorities(self, indices, errors):
        priorities = (errors.detach().abs().flatten() + 1e-6).pow(self.alpha)
        self.priorities[indices] = priorities
        self.max_priority = max(self.max_priority, float(priorities.max().item()))

    def state_dict(self):
        return {
            "capacity": self.capacity,
            "alpha": self.alpha,
            "beta": self.beta,
            "size": self.size,
            "pos": self.pos,
            "max_priority": self.max_priority,
            "inputs": self.inputs[: self.size].detach().cpu(),
            "targets": self.targets[: self.size].detach().cpu(),
            "priorities": self.priorities[: self.size].detach().cpu(),
        }

    def load_state_dict(self, state):
        if int(state["capacity"]) != self.capacity:
            raise ValueError(
                f"replay capacity mismatch: checkpoint has {state['capacity']}, current run has {self.capacity}"
            )

        size = int(state["size"])
        if size > self.capacity:
            raise ValueError("replay checkpoint size exceeds current capacity")

        self.alpha = float(state.get("alpha", self.alpha))
        self.beta = float(state.get("beta", self.beta))
        self.size = size
        self.pos = int(state["pos"]) % self.capacity
        self.max_priority = float(state.get("max_priority", 1.0))
        self.inputs.zero_()
        self.targets.zero_()
        self.priorities.zero_()

        if size > 0:
            self.inputs[:size] = state["inputs"].to(device=self.device, dtype=torch.float32)
            self.targets[:size] = state["targets"].to(device=self.device, dtype=torch.float32)
            self.priorities[:size] = state["priorities"].to(device=self.device, dtype=torch.float32)

    def __len__(self):
        return self.size
