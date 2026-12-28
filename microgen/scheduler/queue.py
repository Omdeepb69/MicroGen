"""Request tracking dataclasses and thread-safe RequestQueue for LLM serving."""

from dataclasses import dataclass, field
from enum import Enum
import threading
import time
from typing import Callable, Dict, List, Optional


class RequestStatus(str, Enum):
    """Lifecycle statuses for an inference request."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass
class Request:
    """Dataclass representing a single generation request and tracking its state & metrics."""

    request_id: str
    prompt: str
    prompt_ids: List[int]
    max_new_tokens: int = 128
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 0.0
    priority: int = 0  # Higher value indicates higher scheduling priority
    status: RequestStatus = RequestStatus.PENDING
    arrival_time: float = field(default_factory=time.perf_counter)
    start_time: Optional[float] = None
    first_token_time: Optional[float] = None
    finish_time: Optional[float] = None
    generated_token_ids: List[int] = field(default_factory=list)
    generated_text: str = ""
    error_message: Optional[str] = None
    finish_reason: Optional[str] = None  # "stop" (EOS), "length" (max_new_tokens), "cancelled", "error"
    # Set with FAILED: "invalid_request" (the request itself can never be served) or "server_error".
    error_type: Optional[str] = None
    # Called from the scheduler thread after new tokens or a terminal status; must not block.
    on_update: Optional[Callable[[], None]] = field(default=None, repr=False, compare=False)

    def notify(self) -> None:
        """Invoke the progress callback, if any."""
        if self.on_update is not None:
            self.on_update()

    def fail(self, message: str, error_type: str = "server_error") -> None:
        """Move the request to FAILED with a diagnosable reason."""
        self.status = RequestStatus.FAILED
        self.error_message = message
        self.error_type = error_type
        self.finish_reason = "error"
        self.finish_time = time.perf_counter()

    @property
    def is_finished(self) -> bool:
        """Return True if request execution has terminated."""
        return self.status in (
            RequestStatus.COMPLETED,
            RequestStatus.CANCELLED,
            RequestStatus.FAILED,
        )

    @property
    def ttft_ms(self) -> float:
        """Time To First Token in milliseconds (first_token_time - arrival_time)."""
        end_t = self.first_token_time if self.first_token_time is not None else self.start_time
        if end_t is not None and self.arrival_time is not None:
            return max(0.0, (end_t - self.arrival_time) * 1000.0)
        return 0.0

    @property
    def tpot_ms(self) -> float:
        """Time Per Output Token in milliseconds."""
        start_t = self.first_token_time if self.first_token_time is not None else self.start_time
        if (
            self.finish_time is not None
            and start_t is not None
            and self.num_generated_tokens > 1
        ):
            return max(
                0.0,
                ((self.finish_time - start_t) * 1000.0) / (self.num_generated_tokens - 1),
            )
        return 0.0

    @property
    def total_latency_ms(self) -> float:
        """Total Request Latency in milliseconds (finish_time - arrival_time)."""
        if self.finish_time is not None and self.arrival_time is not None:
            return max(0.0, (self.finish_time - self.arrival_time) * 1000.0)
        return 0.0

    @property
    def num_prompt_tokens(self) -> int:
        """Return count of tokens in prompt."""
        return len(self.prompt_ids)

    @property
    def num_generated_tokens(self) -> int:
        """Return count of generated tokens so far."""
        return len(self.generated_token_ids)

    @property
    def total_sequence_length(self) -> int:
        """Return total sequence length (prompt + generated)."""
        return self.num_prompt_tokens + self.num_generated_tokens


class RequestQueue:
    """Thread-safe queue managing incoming generation requests with priority support."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: Dict[str, Request] = {}
        self._pending_ids: List[str] = []
        self._dirty: bool = False

    def enqueue(self, request: Request) -> None:
        """Add request to queue; request IDs must be unique among requests the queue holds."""
        with self._lock:
            if request.request_id in self._requests:
                raise ValueError(f"Duplicate request_id {request.request_id!r}.")
            self._requests[request.request_id] = request
            self._pending_ids.append(request.request_id)
            self._dirty = True

    def _ensure_sorted_unlocked(self) -> None:
        """Sort pending IDs lazily by priority (descending) and arrival_time (ascending)."""
        if self._dirty:
            self._pending_ids.sort(
                key=lambda req_id: (
                    -self._requests[req_id].priority,
                    self._requests[req_id].arrival_time,
                )
            )
            self._dirty = False

    def dequeue(self) -> Optional[Request]:
        """Fetch and remove the next highest-priority pending request."""
        with self._lock:
            self._ensure_sorted_unlocked()
            while self._pending_ids:
                req_id = self._pending_ids.pop(0)
                req = self._requests.get(req_id)
                if req and req.status == RequestStatus.PENDING:
                    req.status = RequestStatus.RUNNING
                    req.start_time = time.perf_counter()
                    return req
            return None

    def pop_batch(self, max_batch_size: int) -> List[Request]:
        """Fetch up to max_batch_size pending requests as a batch."""
        batch: List[Request] = []
        with self._lock:
            self._ensure_sorted_unlocked()
            while len(batch) < max_batch_size and self._pending_ids:
                req_id = self._pending_ids.pop(0)
                req = self._requests.get(req_id)
                if req and req.status == RequestStatus.PENDING:
                    req.status = RequestStatus.RUNNING
                    req.start_time = time.perf_counter()
                    batch.append(req)
        return batch

    def requeue(self, request: Request) -> None:
        """Return an admitted-but-unscheduled request to PENDING, keeping its priority order."""
        with self._lock:
            request.status = RequestStatus.PENDING
            request.start_time = None
            self._requests[request.request_id] = request
            if request.request_id not in self._pending_ids:
                self._pending_ids.append(request.request_id)
                self._dirty = True

    def remove(self, request_id: str) -> None:
        """Forget a finished request so the queue does not retain it indefinitely."""
        with self._lock:
            self._requests.pop(request_id, None)
            if request_id in self._pending_ids:
                self._pending_ids.remove(request_id)

    def cancel(self, request_id: str) -> bool:
        """Cancel a request by ID."""
        with self._lock:
            req = self._requests.get(request_id)
            if req and not req.is_finished:
                req.status = RequestStatus.CANCELLED
                req.finish_reason = "cancelled"
                req.finish_time = time.perf_counter()
                if request_id in self._pending_ids:
                    self._pending_ids.remove(request_id)
                return True
            return False

    def get(self, request_id: str) -> Optional[Request]:
        """Lookup request by ID."""
        with self._lock:
            return self._requests.get(request_id)

    def get_pending_requests(self) -> List[Request]:
        """Return list of all currently PENDING requests."""
        with self._lock:
            self._ensure_sorted_unlocked()
            return [
                self._requests[req_id]
                for req_id in self._pending_ids
                if self._requests[req_id].status == RequestStatus.PENDING
            ]

    def get_running_requests(self) -> List[Request]:
        """Return list of all currently RUNNING requests."""
        with self._lock:
            return [
                req for req in self._requests.values() if req.status == RequestStatus.RUNNING
            ]

    def size(self) -> int:
        """Return count of pending requests."""
        with self._lock:
            return len(self._pending_ids)

    def is_empty(self) -> bool:
        """Return True if no pending requests exist."""
        with self._lock:
            return len(self._pending_ids) == 0
