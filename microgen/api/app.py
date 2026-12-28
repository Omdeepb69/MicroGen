"""FastAPI server module implementing OpenAI-compatible HTTP endpoints and SSE streaming."""

import asyncio
import json
import time
import uuid
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Union
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field


from microgen.scheduler.queue import Request, RequestStatus

DEFAULT_REQUEST_TIMEOUT_S = 300.0


# --- OpenAI API Schemas ---


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "microgen-model"
    messages: List[ChatMessage]
    max_tokens: int = Field(default=64, ge=1)
    temperature: float = Field(default=1.0, ge=0.0)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    top_k: int = Field(default=50, ge=0)
    stream: bool = False


class CompletionRequest(BaseModel):
    model: str = "microgen-model"
    prompt: Union[str, List[str]]
    max_tokens: int = Field(default=64, ge=1)
    temperature: float = Field(default=1.0, ge=0.0)
    stream: bool = False


class _RequestWatcher:
    """Wakes an asyncio waiter when the scheduler thread reports progress on a request."""

    def __init__(self, request: Request) -> None:
        self._loop = asyncio.get_running_loop()
        self._event = asyncio.Event()
        request.on_update = self._signal

    def _signal(self) -> None:
        try:
            self._loop.call_soon_threadsafe(self._event.set)
        except RuntimeError:
            # The event loop has closed, so nobody is waiting for this request any more.
            pass

    def clear(self) -> None:
        self._event.clear()

    async def wait(self, timeout: float) -> None:
        await asyncio.wait_for(self._event.wait(), timeout=timeout)


class _IncrementalDecoder:
    """Turns a growing token list into text deltas without splitting multi-token characters."""

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        self._emitted = ""

    def delta(self, token_ids: List[int], final: bool) -> str:
        text = self._tokenizer.decode(token_ids, skip_special_tokens=True)
        if not final and text.endswith("\ufffd"):
            return ""
        # Earlier text is never retracted once sent; emit only what extends past it.
        new_text = text[len(self._emitted):] if len(text) > len(self._emitted) else ""
        self._emitted = text if len(text) > len(self._emitted) else self._emitted
        return new_text


def create_app(
    scheduler: Any = None,
    tokenizer: Any = None,
    request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
) -> FastAPI:
    """Create and configure FastAPI web application instance.

    `scheduler` must be driven by another thread (e.g. `ContinuousBatchingScheduler.run_forever`).
    Requests that make no progress for `request_timeout_s` seconds are cancelled and answered with 504.
    """
    app = FastAPI(title="MicroGen Inference Server", version="0.1.0")

    def _submit(req: Request) -> _RequestWatcher:
        watcher = _RequestWatcher(req)
        scheduler.add_request(req)
        return watcher

    async def _wait_until_finished(req: Request, watcher: _RequestWatcher) -> None:
        try:
            while True:
                watcher.clear()
                if req.is_finished:
                    break
                await watcher.wait(request_timeout_s)
        except asyncio.TimeoutError:
            scheduler.cancel(req.request_id)
            raise HTTPException(status_code=504, detail="Generation timed out.") from None
        except asyncio.CancelledError:
            scheduler.cancel(req.request_id)
            raise
        if req.status == RequestStatus.FAILED:
            status_code = 400 if req.error_type == "invalid_request" else 500
            raise HTTPException(status_code=status_code, detail=f"Generation failed: {req.error_message}")

    def _usage(req: Request) -> Dict[str, int]:
        return {
            "prompt_tokens": req.num_prompt_tokens,
            "completion_tokens": req.num_generated_tokens,
            "total_tokens": req.num_prompt_tokens + req.num_generated_tokens,
        }

    def _stream(req: Request, watcher: _RequestWatcher, make_chunk: Callable[[str, Optional[str]], Dict[str, Any]]) -> StreamingResponse:
        decoder = _IncrementalDecoder(tokenizer)

        async def event_generator() -> AsyncIterator[str]:
            try:
                while True:
                    watcher.clear()
                    finished = req.is_finished
                    text = decoder.delta(list(req.generated_token_ids), final=finished)
                    if text:
                        yield f"data: {json.dumps(make_chunk(text, None))}\n\n"
                    if finished:
                        break
                    await watcher.wait(request_timeout_s)

                if req.status == RequestStatus.FAILED:
                    error = {"error": {"message": f"Generation failed: {req.error_message}", "type": req.error_type}}
                    yield f"data: {json.dumps(error)}\n\n"
                else:
                    yield f"data: {json.dumps(make_chunk('', req.finish_reason))}\n\n"
                yield "data: [DONE]\n\n"
            except asyncio.TimeoutError:
                error = {"error": {"message": "Generation timed out.", "type": "timeout"}}
                yield f"data: {json.dumps(error)}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                # Client disconnects, timeouts and errors all land here: stop wasting compute.
                if not req.is_finished:
                    scheduler.cancel(req.request_id)

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    def _require_engine() -> None:
        if scheduler is None or tokenizer is None:
            raise HTTPException(status_code=503, detail="Inference engine backend not initialized.")

    @app.get("/health")
    def health_check() -> Dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/models")
    def list_models() -> Dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": "microgen-model",
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "microgen",
                }
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatCompletionRequest) -> Any:
        _require_engine()

        prompt = "\n".join([f"{msg.role}: {msg.content}" for msg in request.messages]) + "\nassistant:"
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        req = Request(
            request_id=req_id,
            prompt=prompt,
            prompt_ids=tokenizer.encode(prompt),
            max_new_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
        )
        watcher = _submit(req)

        if request.stream:
            def chat_chunk(text: str, finish_reason: Optional[str]) -> Dict[str, Any]:
                return {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": request.model,
                    "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": finish_reason}],
                }

            return _stream(req, watcher, chat_chunk)

        await _wait_until_finished(req, watcher)
        return {
            "id": req_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": tokenizer.decode(req.generated_token_ids, skip_special_tokens=True),
                    },
                    "finish_reason": req.finish_reason,
                }
            ],
            "usage": _usage(req),
        }

    @app.post("/v1/completions")
    async def completions(request: CompletionRequest) -> Any:
        _require_engine()

        if isinstance(request.prompt, list):
            if len(request.prompt) != 1:
                raise HTTPException(status_code=400, detail="Exactly one prompt per request is supported.")
            prompt_str = request.prompt[0]
        else:
            prompt_str = request.prompt

        req_id = f"cmpl-{uuid.uuid4().hex[:12]}"
        req = Request(
            request_id=req_id,
            prompt=prompt_str,
            prompt_ids=tokenizer.encode(prompt_str),
            max_new_tokens=request.max_tokens,
            temperature=request.temperature,
        )
        watcher = _submit(req)

        if request.stream:
            def completion_chunk(text: str, finish_reason: Optional[str]) -> Dict[str, Any]:
                return {
                    "id": req_id,
                    "object": "text_completion",
                    "created": int(time.time()),
                    "model": request.model,
                    "choices": [{"index": 0, "text": text, "finish_reason": finish_reason}],
                }

            return _stream(req, watcher, completion_chunk)

        await _wait_until_finished(req, watcher)
        return {
            "id": req_id,
            "object": "text_completion",
            "created": int(time.time()),
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "text": tokenizer.decode(req.generated_token_ids, skip_special_tokens=True),
                    "finish_reason": req.finish_reason,
                }
            ],
            "usage": _usage(req),
        }

    return app
