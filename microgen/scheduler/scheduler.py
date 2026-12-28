"""Continuous (iteration-level) batching scheduler.

Every `step()`:

1. Releases requests that were cancelled since the last step.
2. Admits pending requests while batch slots and KV capacity allow. A request's prompt
   prefix may already be cached: in shared paged blocks
   (`PagedKVCacheManager(enable_prefix_caching=True)`) or, failing that, as a copied
   `PrefixKVCache` snapshot.
3. Runs one batched prefill forward pass over admitted requests that still have prompt
   tokens to compute. With `max_prefill_tokens`, at most that many prompt tokens are
   computed per step (chunked prefill), so a long prompt cannot stall decoding for the
   others; a request starts decoding once its whole prompt is computed.
4. Runs one batched decode forward pass over every decoding request.

KV reservation (`kv_reservation`):

- "worst_case" (default): admission reserves `prompt + max_new_tokens` positions, so a
  running request can never run out of KV.
- "on_demand": admission reserves the prompt plus one token; decode grows each request
  as it goes. When the store is full, the most recently admitted request is preempted:
  its KV is freed (and published for prefix reuse), it returns to the front of the
  queue, and on readmission it recomputes `prompt + generated tokens` and carries on
  with the same output.

Requests keep separate KV caches and are batched with
`microgen.runtime.batched_cache.batched_forward`, so a batch's sequences can have
different lengths. If a forward pass fails, the requests in that batch are marked
FAILED with the error, and the scheduler carries on serving the others.
"""

import logging
import math
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch

from microgen.backends.base import BatchedInferenceBackend
from microgen.caching.prefix_cache import PrefixKVCache, restore_prefix, snapshot_prefix
from microgen.runtime.batched_cache import batched_forward
from microgen.runtime.kv_cache import KVCacheStore
from microgen.scheduler.batch import update_requests_with_sampled_tokens
from microgen.scheduler.queue import Request, RequestQueue, RequestStatus

logger = logging.getLogger(__name__)

KV_RESERVATION_POLICIES = ("worst_case", "on_demand")


class ContinuousBatchingScheduler:
    """Continuous batching scheduler dynamically managing prefill and decode iterations."""

    def __init__(
        self,
        backend: BatchedInferenceBackend,
        kv_cache_manager: KVCacheStore,
        max_batch_size: int = 8,
        eos_token_id: Optional[int] = None,
        pad_token_id: int = 0,
        prefix_cache: Optional[PrefixKVCache] = None,
        max_prefill_tokens: Optional[int] = None,
        kv_reservation: str = "worst_case",
    ) -> None:
        if max_batch_size < 1:
            raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")
        if max_prefill_tokens is not None and max_prefill_tokens < 1:
            raise ValueError(f"max_prefill_tokens must be >= 1 or None, got {max_prefill_tokens}")
        if kv_reservation not in KV_RESERVATION_POLICIES:
            raise ValueError(f"kv_reservation must be one of {KV_RESERVATION_POLICIES}, got {kv_reservation!r}")
        self.max_prefill_tokens = max_prefill_tokens
        self.kv_reservation = kv_reservation
        self.backend = backend
        self.kv_cache_manager = kv_cache_manager
        self.max_batch_size = max_batch_size
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.prefix_cache = prefix_cache

        self.request_queue = RequestQueue()
        # Admitted requests with prompt tokens still to compute, in admission order.
        self.prefilling_requests: List[Request] = []
        # Requests computing one token per step.
        self.running_requests: List[Request] = []
        self.prefix_hits = 0
        self.prefix_tokens_reused = 0
        self.num_preemptions = 0

        # Per admitted request: tokens to compute before decoding, and how many are done.
        self._prefill_targets: Dict[str, List[int]] = {}
        self._prefill_done: Dict[str, int] = {}
        self._admission_order: Dict[str, int] = {}
        self._admissions = 0

        self._wakeup = threading.Event()
        self._stop = threading.Event()

        self.profiling_stats: Dict[str, float] = {}
        self.reset_profiling()

    def reset_profiling(self) -> None:
        """Reset accumulated micro-profiling latency metrics."""
        self.profiling_stats = {
            "queue_pop_ms": 0.0,
            "kv_manage_ms": 0.0,
            "backend_cuda_ms": 0.0,
            "python_loop_ms": 0.0,
            "total_steps": 0.0,
        }

    def get_profile_breakdown(self) -> Dict[str, float]:
        """Return granular micro-profiling latency breakdown and overhead ratios.

        `backend_cuda_ms` is host wall-clock time around the forward pass and sampling;
        sampling reads tokens back to the host, which synchronizes the device.
        """
        q_pop = self.profiling_stats["queue_pop_ms"]
        kv_mg = self.profiling_stats["kv_manage_ms"]
        b_cuda = self.profiling_stats["backend_cuda_ms"]
        py_loop = self.profiling_stats["python_loop_ms"]
        tot_ms = q_pop + kv_mg + b_cuda + py_loop
        overhead_ms = q_pop + kv_mg + py_loop
        overhead_ratio = (overhead_ms / tot_ms) if tot_ms > 0 else 0.0

        return {
            "queue_pop_ms": q_pop,
            "kv_manage_ms": kv_mg,
            "backend_cuda_ms": b_cuda,
            "python_loop_ms": py_loop,
            "total_scheduler_ms": tot_ms,
            "scheduler_overhead_ms": overhead_ms,
            "scheduler_overhead_ratio": overhead_ratio,
            "total_steps": self.profiling_stats["total_steps"],
        }

    def _timed(self, stat: str, start: float) -> None:
        self.profiling_stats[stat] += (time.perf_counter() - start) * 1000.0

    # ------------------------------------------------------------------ submission

    def add_request(self, request: Request) -> None:
        """Submit a new generation request to the scheduler queue."""
        self.request_queue.enqueue(request)
        self._wakeup.set()

    def cancel(self, request_id: str) -> bool:
        """Cancel a pending or running request (safe to call from any thread).

        A pending request is dropped immediately; a running one releases its KV cache
        on the scheduler's next step.
        """
        req = self.request_queue.get(request_id)
        was_pending = req is not None and req.status == RequestStatus.PENDING
        cancelled = self.request_queue.cancel(request_id)
        if cancelled:
            if was_pending and req is not None:
                # Never admitted, so no scheduler state refers to it.
                self.request_queue.remove(request_id)
                req.notify()
            self._wakeup.set()
        return cancelled

    def has_work(self) -> bool:
        """Return True if any request is pending, prefilling or running."""
        return bool(self.running_requests or self.prefilling_requests) or not self.request_queue.is_empty()

    # ------------------------------------------------------------------ execution

    def step(self) -> List[Request]:
        """Perform one iteration of continuous batching execution.

        Returns list of requests that finished in this step.
        """
        self.profiling_stats["total_steps"] += 1.0
        finished: List[Request] = []

        t0 = time.perf_counter()
        finished.extend(self._release_finished(self.prefilling_requests + self.running_requests))
        self._drop_inactive()
        self._timed("python_loop_ms", t0)

        finished.extend(self._admit())
        if self.prefilling_requests:
            finished.extend(self._execute_prefill())
        if self.running_requests:
            finished.extend(self._execute_decode())

        t0 = time.perf_counter()
        self._drop_inactive()
        self._timed("python_loop_ms", t0)
        return finished

    def _drop_inactive(self) -> None:
        self.prefilling_requests = [r for r in self.prefilling_requests if r.status == RequestStatus.RUNNING]
        self.running_requests = [r for r in self.running_requests if r.status == RequestStatus.RUNNING]

    @staticmethod
    def _tokens_to_compute(req: Request) -> List[int]:
        """Tokens whose K/V must exist before decoding: the prompt, plus all generated
        tokens but the last when a preempted request resumes (the last is fed by decode)."""
        return list(req.prompt_ids) + req.generated_token_ids[:-1]

    def _admit(self) -> List[Request]:
        """Move pending requests into prefill; returns requests rejected as FAILED."""
        available_slots = self.max_batch_size - len(self.running_requests) - len(self.prefilling_requests)
        if available_slots <= 0 or self.request_queue.is_empty():
            return []

        t0 = time.perf_counter()
        candidates = self.request_queue.pop_batch(available_slots)
        self._timed("queue_pop_ms", t0)

        context_limit = self.backend.max_sequence_length
        rejected: List[Request] = []
        for index, req in enumerate(candidates):
            max_seq_len = req.num_prompt_tokens + req.max_new_tokens
            target = self._tokens_to_compute(req)
            reserve = max_seq_len if self.kv_reservation == "worst_case" else len(target) + 1
            if req.num_prompt_tokens == 0:
                req.fail("Prompt is empty; at least one prompt token is required.", "invalid_request")
            elif req.max_new_tokens < 1:
                req.fail(f"max_new_tokens must be >= 1, got {req.max_new_tokens}.", "invalid_request")
            elif context_limit is not None and max_seq_len > context_limit:
                # Rejected here so it cannot fail (or, on CUDA, poison) a batch it shares with others.
                req.fail(
                    f"Prompt ({req.num_prompt_tokens} tokens) + max_new_tokens ({req.max_new_tokens}) exceeds "
                    f"the model's {context_limit}-position context.",
                    "invalid_request",
                )
            elif not self.kv_cache_manager.fits_at_all(max_seq_len):
                req.fail(
                    f"Request needs {max_seq_len} KV positions, more than the KV cache can ever hold.",
                    "invalid_request",
                )
            elif not self.kv_cache_manager.can_allocate(reserve, prompt_ids=target):
                # Out of KV capacity: keep this and every later candidate waiting, in order.
                for waiting in candidates[index:]:
                    self.request_queue.requeue(waiting)
                break
            else:
                t0 = time.perf_counter()
                cache = self.kv_cache_manager.allocate(req.request_id, max_seq_len=reserve, prompt_ids=target)
                self._prefill_targets[req.request_id] = target
                self._prefill_done[req.request_id] = self._reuse_prefix(req.request_id, target, cache)
                self._admissions += 1
                self._admission_order[req.request_id] = self._admissions
                self.prefilling_requests.append(req)
                self._timed("kv_manage_ms", t0)
                continue
            self._finalize(req)
            rejected.append(req)
        return rejected

    def _reuse_prefix(self, request_id: str, target: Sequence[int], cache: Any) -> int:
        """Return leading `target` tokens already in `cache`: shared blocks, else a copied snapshot."""
        shared = self.kv_cache_manager.cached_prefix_length(request_id)
        if shared > 0:
            self.prefix_hits += 1
            self.prefix_tokens_reused += shared
            return shared
        if self.prefix_cache is None:
            return 0
        match = self.prefix_cache.match_prefix(list(target))
        if match is None:
            return 0
        matched_len, snapshot = match
        # Keep at least one token to run, so the step produces next-token logits.
        reuse = min(matched_len, len(target) - 1)
        if reuse <= 0:
            return 0
        restore_prefix(snapshot, cache, reuse)
        self.prefix_hits += 1
        self.prefix_tokens_reused += reuse
        return reuse

    def _execute_prefill(self) -> List[Request]:
        """Compute the next prompt chunk of prefilling requests in one batched forward pass."""
        budget = self.max_prefill_tokens if self.max_prefill_tokens is not None else math.inf
        requests: List[Request] = []
        chunks: List[List[int]] = []
        for req in self.prefilling_requests:
            if budget <= 0:
                break
            target = self._prefill_targets[req.request_id]
            done = self._prefill_done[req.request_id]
            take = int(min(len(target) - done, budget))
            requests.append(req)
            chunks.append(target[done : done + take])
            budget -= take

        caches = [self.kv_cache_manager.get(req.request_id) for req in requests]
        logits = self._forward(requests, caches, chunks)
        if logits is None:
            return self._release_finished(requests)

        t0 = time.perf_counter()
        completed_rows: List[int] = []
        for row, (req, chunk) in enumerate(zip(requests, chunks)):
            self._prefill_done[req.request_id] += len(chunk)
            if self._prefill_done[req.request_id] == len(self._prefill_targets[req.request_id]):
                completed_rows.append(row)
        self._timed("python_loop_ms", t0)

        to_sample: List[Tuple[int, Request]] = []
        for row in completed_rows:
            req = requests[row]
            target = self._prefill_targets.pop(req.request_id)
            del self._prefill_done[req.request_id]
            self.prefilling_requests.remove(req)
            t0 = time.perf_counter()
            self.kv_cache_manager.publish_prefix(req.request_id, target)
            if self.prefix_cache is not None and not req.generated_token_ids and not self.prefix_cache.contains(target):
                self.prefix_cache.insert(target, snapshot_prefix(caches[row], len(target)))
            self._timed("kv_manage_ms", t0)
            if req.generated_token_ids:
                self.running_requests.append(req)  # resumed after preemption: next token is already known
            else:
                to_sample.append((row, req))

        if to_sample:
            sampled = self._sample([req for _, req in to_sample], logits[[row for row, _ in to_sample]])
            if sampled is None:
                return self._release_finished(requests)
            t0 = time.perf_counter()
            sampled_requests = [req for _, req in to_sample]
            update_requests_with_sampled_tokens(sampled_requests, sampled, eos_token_id=self.eos_token_id)
            for req in sampled_requests:
                if req.status == RequestStatus.RUNNING:
                    self.running_requests.append(req)
                    req.notify()
            self._timed("python_loop_ms", t0)
        return self._release_finished(requests)

    def _execute_decode(self) -> List[Request]:
        """Run one batched decode forward pass for all decoding requests."""
        if self.kv_reservation == "on_demand":
            self._grow_for_decode()
        requests = list(self.running_requests)
        if not requests:
            return []
        caches = [self.kv_cache_manager.get(req.request_id) for req in requests]
        new_tokens = [[req.generated_token_ids[-1]] for req in requests]

        logits = self._forward(requests, caches, new_tokens)
        sampled = self._sample(requests, logits) if logits is not None else None
        if sampled is None:
            return self._release_finished(requests)

        t0 = time.perf_counter()
        update_requests_with_sampled_tokens(requests, sampled, eos_token_id=self.eos_token_id)
        for req in requests:
            if req.status == RequestStatus.RUNNING:
                req.notify()
        self._timed("python_loop_ms", t0)
        return self._release_finished(requests)

    def _grow_for_decode(self) -> None:
        """Give every decoding request room for one more token, preempting newest-first if needed."""
        t0 = time.perf_counter()
        for req in sorted(self.running_requests, key=lambda r: self._admission_order[r.request_id]):
            if req not in self.running_requests:
                continue  # preempted while making room for an older request
            needed = len(req.prompt_ids) + len(req.generated_token_ids)
            while not self.kv_cache_manager.ensure_capacity(req.request_id, needed):
                victim = self._newest_admitted()
                self._preempt(victim)
                if victim is req:
                    break
        self._timed("kv_manage_ms", t0)

    def _newest_admitted(self) -> Request:
        return max(
            self.prefilling_requests + self.running_requests, key=lambda r: self._admission_order[r.request_id]
        )

    def _preempt(self, req: Request) -> None:
        """Free a request's KV and send it back to the queue; it recomputes on readmission."""
        logger.info(
            "preempting request to free KV blocks",
            extra={"request_id": req.request_id, "generated_tokens": len(req.generated_token_ids)},
        )
        self.kv_cache_manager.publish_prefix(req.request_id, self._tokens_to_compute(req))
        self.kv_cache_manager.free(req.request_id)
        self._prefill_targets.pop(req.request_id, None)
        self._prefill_done.pop(req.request_id, None)
        self._admission_order.pop(req.request_id, None)
        if req in self.prefilling_requests:
            self.prefilling_requests.remove(req)
        if req in self.running_requests:
            self.running_requests.remove(req)
        self.request_queue.requeue(req)
        self.num_preemptions += 1

    def _forward(
        self, requests: List[Request], caches: Sequence[Any], new_tokens: List[List[int]]
    ) -> Optional[torch.Tensor]:
        """Batched forward returning last-token logits; on failure marks every request FAILED and returns None."""
        if any(cache is None for cache in caches):
            missing = [r.request_id for r, c in zip(requests, caches) if c is None]
            raise RuntimeError(f"Missing KV cache state for active requests {missing}")

        t0 = time.perf_counter()
        try:
            return batched_forward(self.backend, caches, new_tokens, pad_token_id=self.pad_token_id)
        except Exception as exc:  # noqa: BLE001 - isolate the failure to this batch, keep serving others
            self._fail_batch(requests, exc, "batched forward failed")
            return None
        finally:
            self._timed("backend_cuda_ms", t0)

    def _sample(self, requests: List[Request], logits: torch.Tensor) -> Optional[List[int]]:
        """Sample one token per row with each request's settings; on failure marks them FAILED."""
        t0 = time.perf_counter()
        try:
            return [
                int(
                    self.backend.sample(
                        logits[row : row + 1], temperature=req.temperature, top_k=req.top_k, top_p=req.top_p
                    ).item()
                )
                for row, req in enumerate(requests)
            ]
        except Exception as exc:  # noqa: BLE001 - isolate the failure to this batch, keep serving others
            self._fail_batch(requests, exc, "sampling failed")
            return None
        finally:
            self._timed("backend_cuda_ms", t0)

    @staticmethod
    def _fail_batch(requests: List[Request], exc: Exception, message: str) -> None:
        logger.exception(message, extra={"request_ids": [r.request_id for r in requests]})
        for req in requests:
            req.fail(f"{type(exc).__name__}: {exc}")

    def _release_finished(self, requests: Sequence[Request]) -> List[Request]:
        """Free resources of finished requests in `requests` and return them."""
        finished = [req for req in requests if req.is_finished]
        for req in finished:
            self._finalize(req)
        return finished

    def _finalize(self, req: Request) -> None:
        t0 = time.perf_counter()
        if req.status == RequestStatus.COMPLETED and req.generated_token_ids:
            # The last sampled token was never fed back, so its K/V does not exist.
            self.kv_cache_manager.publish_prefix(req.request_id, self._tokens_to_compute(req))
        self.kv_cache_manager.free(req.request_id)
        self._prefill_targets.pop(req.request_id, None)
        self._prefill_done.pop(req.request_id, None)
        self._admission_order.pop(req.request_id, None)
        self.request_queue.remove(req.request_id)
        self._timed("kv_manage_ms", t0)
        req.notify()

    # ------------------------------------------------------------------ drivers

    def run_until_complete(self) -> List[Request]:
        """Execute step() continuously until all requests in queue and running pool finish."""
        all_completed: List[Request] = []
        while self.has_work():
            all_completed.extend(self.step())
        return all_completed

    def run_forever(self) -> None:
        """Serve requests until `shutdown()`; blocks on an event while idle instead of polling.

        Must run on a single thread, which then owns all scheduler state. On exit,
        requests that have not finished are failed so no caller waits forever.
        """
        self._stop.clear()
        try:
            while not self._stop.is_set():
                self._wakeup.clear()
                if not self.has_work():
                    self._wakeup.wait()
                    continue
                self.step()
        except Exception as exc:
            logger.exception("scheduler step failed; failing all in-flight requests")
            self._fail_all(f"Scheduler failure: {type(exc).__name__}: {exc}")
            raise
        self._fail_all("Scheduler shut down before the request finished.")

    def shutdown(self) -> None:
        """Ask `run_forever()` to stop after the current step (safe to call from any thread)."""
        self._stop.set()
        self._wakeup.set()

    def _fail_all(self, message: str) -> None:
        unfinished: Set[str] = set()
        for req in self.prefilling_requests + self.running_requests + self.request_queue.get_pending_requests():
            if not req.is_finished and req.request_id not in unfinished:
                unfinished.add(req.request_id)
                req.fail(message)
                self._finalize(req)
        self.prefilling_requests = []
        self.running_requests = []
