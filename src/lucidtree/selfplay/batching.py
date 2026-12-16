"""
Batch network evaluations across self-play games (RL plan phase 5).

The search evaluates one position at a time, which wastes a GPU: on the Mac
Mini, MPS does ~3,500 evaluations/s at batch 64 but only a few hundred at
batch 1. Virtual loss would batch inside one search, but it changes which
node is selected, i.e. the algorithm. So the batch is formed *across* games
instead: every game runs the unmodified ``MCTS.run`` in its own thread, and
the "model" it is given is a :class:`BatchedModel` whose forward pass hands
the position to a :class:`BatchEvaluator` and blocks. Once every running game
is waiting on an evaluation, they are all run as one batch and the games
carry on. Each search sees exactly the calls it makes today; only who
computes the answer changes.

Threads are enough because a game thread is always either doing its Python
bookkeeping (under the GIL) or waiting on the network. Python work across the
games of one process is therefore serial; use several worker processes, each
with its own evaluator, to use more cores.

A batched forward pass does not give bit-identical floats to a batch-1 pass
(and MPS differs from CPU), so games differ from a ``--concurrent-games 1``
run in the low bits of the network output. The search algorithm is the same.
"""

from __future__ import annotations

import threading
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

import torch

from lucidtree.nn.model import PolicyValueModel


class _Request:
    __slots__ = ("done", "error", "logits", "value", "x")

    def __init__(self, x: torch.Tensor) -> None:
        self.x = x
        self.done = threading.Event()
        self.logits: torch.Tensor | None = None
        self.value: torch.Tensor | None = None
        self.error: BaseException | None = None


class BatchEvaluator:
    """
    Runs the network for many game threads at once.

    A game thread calls :meth:`register` before its first evaluation and
    :meth:`unregister` when it stops, and wraps anything slow that is not a
    search (referee scoring) in :meth:`paused`.

    There is no evaluator thread, and at most one game thread runs at a time
    (the threads would only fight over the GIL): a thread that asks for an
    evaluation first wakes one thread whose answer is ready, and waits. The
    thread that finds every registered thread waiting runs the whole batch
    itself (up to `max_batch` positions) and carries on with its own answer;
    the others are woken one by one as the running thread blocks again.

    A registered thread that blocks on something else without :meth:`paused`
    delays the batch until it comes back; it cannot deadlock it.
    """

    def __init__(
        self,
        model: PolicyValueModel,
        device: torch.device,
        *,
        max_batch: int = 256,
    ) -> None:
        if max_batch < 1:
            raise ValueError("max_batch must be at least 1")
        self.model = model
        self.device = device
        self.max_batch = max_batch
        self.batches = 0
        self.evaluations = 0
        self._lock = threading.Lock()
        self._pending: list[_Request] = []  # waiting for a batch
        self._answered: list[_Request] = []  # answered, thread not yet woken
        self._active = 0
        self._closed = False

    def register(self) -> None:
        with self._lock:
            self._active += 1

    def unregister(self) -> None:
        with self._lock:
            self._active -= 1
            batch = self._hand_off()
        if batch:
            self._run(batch)
            # This thread is leaving, so someone else has to carry on.
            with self._lock:
                self._hand_off()

    @contextmanager
    def paused(self) -> Generator[None]:
        """The calling game thread will not ask for evaluations for a while."""
        self.unregister()
        try:
            yield
        finally:
            self.register()

    def evaluate(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate one position (1, C, H, W); blocks until its batch has run."""
        request = _Request(x)
        with self._lock:
            if self._closed:
                raise RuntimeError("the batch evaluator is closed")
            self._pending.append(request)
            batch = self._hand_off()
        if batch:
            self._run(batch)
        request.done.wait()
        if request.error is not None:
            raise RuntimeError("batched evaluation failed") from request.error
        assert request.logits is not None and request.value is not None  # noqa: S101
        return request.logits, request.value

    def _hand_off(self) -> list[_Request]:
        """
        Called (with the lock held) by a thread about to stop running. Wakes
        one answered thread if there is one; otherwise, if every registered
        thread is waiting, returns the batch the caller must run.
        """
        if self._answered:
            self._answered.pop().done.set()
            return []
        if self._pending and len(self._pending) >= self._active:
            batch = self._pending[: self.max_batch]
            del self._pending[: self.max_batch]
            return batch
        return []

    def _run(self, batch: list[_Request]) -> None:
        """Evaluate `batch`, then let exactly one of its threads run."""
        try:
            # no_grad is per thread, and a thread that is leaving has none.
            with torch.inference_mode():
                x = torch.cat([request.x for request in batch]).to(self.device)
                logits, value = self.model(x)
                logits = logits.float().cpu()
                value = value.float().cpu()
            for i, request in enumerate(batch):
                request.logits = logits[i : i + 1]
                request.value = value[i : i + 1]
        except BaseException as exc:  # noqa: BLE001 - re-raised in the game threads
            for request in batch:
                request.error = exc
        with self._lock:
            self.batches += 1
            self.evaluations += len(batch)
            self._answered.extend(batch)
            self._answered.pop().done.set()

    def close(self) -> None:
        """Fail any evaluation still waiting; later ones are refused."""
        with self._lock:
            self._closed = True
            waiting = self._pending + self._answered
            self._pending, self._answered = [], []
        for request in waiting:
            if request.logits is None and request.error is None:
                request.error = RuntimeError("the batch evaluator was closed")
            request.done.set()

    def stats(self) -> dict[str, Any]:
        return {
            "batches": self.batches,
            "evaluations": self.evaluations,
            "mean_batch": self.evaluations / self.batches if self.batches else 0.0,
        }


class BatchedModel(PolicyValueModel):
    """
    Stands in for a network: its forward pass is answered by a
    :class:`BatchEvaluator`. Give it to ``MCTS``/``NetworkPicker`` with the
    CPU as device; the evaluator moves batches to the real device.
    """

    _evaluator: BatchEvaluator

    def __init__(self, evaluator: BatchEvaluator) -> None:
        super().__init__()
        # Not a submodule: the real network belongs to the evaluator.
        object.__setattr__(self, "_evaluator", evaluator)
        self.feature_set = evaluator.model.feature_set

    def config(self) -> dict[str, Any]:
        return self._evaluator.model.config()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._evaluator.evaluate(x)
