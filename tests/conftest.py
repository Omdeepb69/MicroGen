"""Shared test configuration."""

import os

import torch

# Without a GPU, run Triton kernels in Triton's CPU interpreter so their logic is tested.
# Must be set before `triton` is first imported (microgen imports it on package import).
if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")


def _patch_triton_interpreter_for_numpy_2_4() -> None:
    """Triton 3.6's interpreter calls int() on 1-element arrays, which NumPy >= 2.4 rejects.

    That breaks every runtime loop bound in interpreted kernels. Re-register the
    interpreter's tensor `__index__` to read the element with `.item()`. Test-only:
    compiled (GPU) kernels never go through the interpreter.
    """
    try:
        from triton.runtime import interpreter
    except ImportError:
        return
    original = interpreter._patch_lang_tensor

    def patched(tensor, scope):
        original(tensor, scope)
        scope.set_attr(tensor, "__index__", lambda self: int(self.handle.data.reshape(-1)[0]))

    interpreter._patch_lang_tensor = patched


if os.environ.get("TRITON_INTERPRET") == "1":
    _patch_triton_interpreter_for_numpy_2_4()
