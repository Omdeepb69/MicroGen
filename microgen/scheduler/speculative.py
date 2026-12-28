"""Speculative decoding (Leviathan et al., 2023; Chen et al., 2023).

Each round the draft model proposes K tokens autoregressively. The target model then
scores all K in a single forward pass, and the proposals are accepted or rejected
left to right:

* temperature <= 0 (greedy): a proposal is accepted iff it equals the target's argmax,
  so the output is exactly the target model's greedy continuation.
* temperature > 0: a proposal x drawn from the draft distribution q is accepted with
  probability min(1, p(x)/q(x)). On rejection a token is drawn from
  normalize(max(0, p - q)). The output then follows the target distribution p.

If all K are accepted, a bonus token is drawn from the target's last position. Both
KV caches are rolled back to the accepted prefix after each round.
"""

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import torch

from microgen.backends.base import BatchedInferenceBackend
from microgen.backends.pytorch import filtered_probabilities
from microgen.runtime.kv_cache import KVCacheState


@dataclass
class SpeculativeResult:
    """Output token sequence (prompt + generated) and speculative execution statistics.

    `total_accepted_tokens` counts accepted draft proposals only, so `acceptance_rate`
    is the fraction of draft proposals the target accepted.
    """
    output_ids: List[int]
    total_drafted_tokens: int
    total_accepted_tokens: int
    acceptance_rate: float
    num_steps: int


def rejection_sample_token(
    draft_probs: torch.Tensor,
    target_probs: torch.Tensor,
    draft_token: int,
    generator: Optional[torch.Generator] = None,
) -> Tuple[bool, int]:
    """Speculative rejection sampling step for one proposed token.

    `draft_probs` must be the distribution `draft_token` was actually sampled from.

    Returns:
        (is_accepted, token_id): True and draft_token if accepted; False and a token
        resampled from the residual distribution if rejected.
    """
    p_draft = float(draft_probs[0, draft_token].item())
    p_target = float(target_probs[0, draft_token].item())

    if p_target >= p_draft:
        return True, draft_token

    acceptance_prob = p_target / max(p_draft, 1e-12)
    if float(torch.rand(1, generator=generator).item()) < acceptance_prob:
        return True, draft_token

    residual = torch.clamp(target_probs - draft_probs, min=0.0)
    residual_sum = residual.sum()
    # residual_sum == 0 only when p == q up to rounding, in which case p is the right fallback.
    distribution = residual / residual_sum if residual_sum > 0 else target_probs
    return False, int(torch.multinomial(distribution, num_samples=1, generator=generator).item())


class SpeculativeEngine:
    """Speculative decoding with a draft backend and a target backend (batch size 1)."""

    def __init__(
        self,
        draft_backend: BatchedInferenceBackend,
        target_backend: BatchedInferenceBackend,
        num_draft_tokens: int = 4,
    ) -> None:
        if num_draft_tokens < 1:
            raise ValueError(f"num_draft_tokens must be >= 1, got {num_draft_tokens}")
        self.draft_backend = draft_backend
        self.target_backend = target_backend
        self.num_draft_tokens = num_draft_tokens

    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 20,
        draft_cache: Optional[KVCacheState] = None,
        target_cache: Optional[KVCacheState] = None,
        temperature: float = 1.0,
        eos_token_id: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> SpeculativeResult:
        """Generate up to `max_new_tokens` tokens after `prompt_ids` (shape (1, prompt_len))."""
        if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1 or prompt_ids.shape[1] == 0:
            raise ValueError(f"prompt_ids must have shape (1, prompt_len>0), got {tuple(prompt_ids.shape)}")
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")

        draft_cache = draft_cache if draft_cache is not None else KVCacheState()
        target_cache = target_cache if target_cache is not None else KVCacheState()
        prompt = [int(t) for t in prompt_ids[0].tolist()]

        # Invariant: each cache holds the sequence except its `*_pending` tokens.
        if len(prompt) > 1:
            context = torch.tensor([prompt[:-1]], device=prompt_ids.device)
            self.draft_backend.forward(context, cache=draft_cache)
            self.target_backend.forward(context, cache=target_cache)
        draft_pending = [prompt[-1]]
        target_pending = [prompt[-1]]

        generated: List[int] = []
        total_drafted = 0
        total_accepted = 0
        num_steps = 0

        while len(generated) < max_new_tokens:
            num_steps += 1
            k = min(self.num_draft_tokens, max_new_tokens - len(generated))

            drafts, draft_dists = self._propose(draft_pending, draft_cache, k, temperature, prompt_ids.device, generator)
            total_drafted += k

            verify_ids = torch.tensor([target_pending + drafts], device=prompt_ids.device)
            target_logits, _ = self.target_backend.forward(verify_ids, cache=target_cache)
            target_logits = target_logits[0]  # (1 + k, vocab)

            accepted, next_token = self._verify(drafts, draft_dists, target_logits, temperature, generator)
            total_accepted += accepted
            emitted = drafts[:accepted] + [next_token]

            if accepted < k:
                target_cache.rollback(k - accepted)
                draft_cache.rollback(k - 1 - accepted)
                draft_pending = [next_token]
            else:
                # The draft never consumed its own last proposal.
                draft_pending = [drafts[-1], next_token]
            target_pending = [next_token]

            for token in emitted:
                if len(generated) >= max_new_tokens:
                    break
                generated.append(token)
                if eos_token_id is not None and token == eos_token_id:
                    max_new_tokens = len(generated)
                    break

        return SpeculativeResult(
            output_ids=prompt + generated,
            total_drafted_tokens=total_drafted,
            total_accepted_tokens=total_accepted,
            acceptance_rate=(total_accepted / total_drafted) if total_drafted else 0.0,
            num_steps=num_steps,
        )

    def _propose(
        self,
        pending: List[int],
        cache: Any,
        k: int,
        temperature: float,
        device: torch.device,
        generator: Optional[torch.Generator],
    ) -> Tuple[List[int], List[Optional[torch.Tensor]]]:
        """Draft k tokens; returns the tokens and the distributions they were sampled from."""
        logits, _ = self.draft_backend.forward(torch.tensor([pending], device=device), cache=cache)
        step_logits = logits[:, -1, :]
        drafts: List[int] = []
        dists: List[Optional[torch.Tensor]] = []
        for i in range(k):
            if temperature <= 0.0:
                token = int(torch.argmax(step_logits, dim=-1).item())
                dists.append(None)
            else:
                dist = filtered_probabilities(step_logits, temperature=temperature)
                token = int(torch.multinomial(dist, num_samples=1, generator=generator).item())
                dists.append(dist)
            drafts.append(token)
            if i < k - 1:
                logits, _ = self.draft_backend.forward(torch.tensor([[token]], device=device), cache=cache)
                step_logits = logits[:, -1, :]
        return drafts, dists

    @staticmethod
    def _verify(
        drafts: List[int],
        draft_dists: List[Optional[torch.Tensor]],
        target_logits: torch.Tensor,
        temperature: float,
        generator: Optional[torch.Generator],
    ) -> Tuple[int, int]:
        """Return (number of accepted drafts, the corrected or bonus token that follows them)."""
        for i, token in enumerate(drafts):
            row = target_logits[i : i + 1]
            if temperature <= 0.0:
                best = int(torch.argmax(row, dim=-1).item())
                if best != token:
                    return i, best
                continue
            draft_dist = draft_dists[i]
            assert draft_dist is not None
            target_dist = filtered_probabilities(row, temperature=temperature).to(draft_dist.device)
            is_accepted, resampled = rejection_sample_token(draft_dist, target_dist, token, generator)
            if not is_accepted:
                return i, resampled

        bonus_row = target_logits[len(drafts) : len(drafts) + 1]
        if temperature <= 0.0:
            return len(drafts), int(torch.argmax(bonus_row, dim=-1).item())
        bonus_dist = filtered_probabilities(bonus_row, temperature=temperature)
        return len(drafts), int(torch.multinomial(bonus_dist, num_samples=1, generator=generator).item())
