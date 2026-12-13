"""Opt-in context budgeting using complete conversation turns."""
import copy
import json
import math
from dataclasses import dataclass
from typing import Callable, Optional

from qwen_agent.agents.assistant import Assistant
from qwen_agent.llm.schema import SYSTEM, USER, Message
from qwen_agent.utils.tokenization_qwen import tokenizer


class ContextBudgetExceeded(ValueError):
    """Mandatory context cannot fit without discarding required information."""


@dataclass(frozen=True)
class ContextMetrics:
    original_tokens: int
    retained_tokens: int
    tool_tokens: int
    dropped_turns: int
    summary_tokens: int


class ContextPolicy:
    """Estimate serialized context size; provider-specific token accounting may differ.

    System messages and the latest user turn are mandatory. Earlier turns are
    retained atomically, in original order, with configurable priorities.
    """

    def __init__(self, max_tokens: int, *, reserved_tokens: int = 0,
                 max_tool_tokens: Optional[int] = None,
                 max_history_tokens: Optional[int] = None,
                 count_tokens: Callable[[str], int] = tokenizer.count_tokens,
                 priority: Optional[Callable] = None,
                 summarize: Optional[Callable] = None):
        if max_tokens <= 0 or not 0 <= reserved_tokens < max_tokens:
            raise ValueError('Invalid context budget')
        if any(x is not None and x < 0 for x in (max_tool_tokens, max_history_tokens)):
            raise ValueError('Invalid component budget')
        self.max_tokens = max_tokens
        self.reserved_tokens = reserved_tokens
        self.max_tool_tokens = max_tool_tokens
        self.max_history_tokens = max_history_tokens
        self.count_tokens = count_tokens
        self.priority = priority
        self.summarize = summarize

    def _count(self, value):
        return self.count_tokens(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')))

    def _message_cost(self, messages):
        # Count message envelopes and preserve metadata and multimodal parts.
        return sum(self._count(m.model_dump(mode='json')) + 4 for m in messages)

    def apply(self, messages, functions=None):
        messages = copy.deepcopy(messages)
        system, turns = [], []
        for msg in messages:
            if msg.role == SYSTEM:
                if turns or system:
                    raise ValueError('A system message must be first and unique')
                system.append(msg)
            elif msg.role == USER:
                turns.append([msg])
            elif turns:
                turns[-1].append(msg)
            else:
                raise ValueError('Conversation must begin with a user message')
        if not turns:
            raise ValueError('A user turn is required')

        tool_tokens = self._count(functions) if functions else 0
        if self.max_tool_tokens is not None and tool_tokens > self.max_tool_tokens:
            raise ContextBudgetExceeded('Tool definitions exceed their budget')
        limit = self.max_tokens - self.reserved_tokens - tool_tokens
        mandatory = self._message_cost(system + turns[-1])
        if mandatory > limit:
            raise ContextBudgetExceeded('System and latest turn exceed the available context budget')

        costs = [self._message_cost(turn) for turn in turns[:-1]]
        history_limit = limit - mandatory
        if self.max_history_tokens is not None:
            history_limit = min(history_limit, self.max_history_tokens)
        remaining = history_limit
        scores = []
        for i, turn in enumerate(turns[:-1]):
            score = self.priority(copy.deepcopy(turn), copy.deepcopy(turns[-1])) if self.priority else i
            if not math.isfinite(score):
                raise ValueError('Turn priorities must be finite')
            scores.append((score, i))
        selected = set()
        for _, i in sorted(scores, reverse=True):
            if costs[i] <= remaining:
                selected.add(i)
                remaining -= costs[i]

        # A summary is optional and treated as user-provided historical context,
        # never as a system instruction. Do not summarize multimodal or tool turns.
        dropped = [turn for i, turn in enumerate(turns[:-1]) if i not in selected]
        summary = []
        eligible = [turn for turn in dropped if all(isinstance(m.content, str) and
                    not m.function_call and m.role in (USER, 'assistant') for m in turn)]
        if self.summarize and eligible and remaining > 0:
            text = self.summarize(copy.deepcopy(eligible))
            if not isinstance(text, str):
                raise TypeError('Summarizer must return text')
            candidate = [Message(role=USER, content='Historical conversation summary:\n' + text)] if text else []
            if self._message_cost(candidate) <= remaining:
                summary = candidate
        kept = system + summary
        for i, turn in enumerate(turns[:-1]):
            if i in selected:
                kept.extend(turn)
        kept.extend(turns[-1])
        metrics = ContextMetrics(self._message_cost(messages) + tool_tokens,
                                 self._message_cost(kept) + tool_tokens,
                                 tool_tokens, len(dropped), self._message_cost(summary))
        return kept, metrics


class ContextAwareAssistant(Assistant):
    """Apply the policy after Assistant retrieval and before each model request."""

    def __init__(self, *args, context_policy: ContextPolicy, context_metrics_callback=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.context_policy = context_policy
        self.context_metrics_callback = context_metrics_callback

    def _call_llm(self, messages, functions=None, stream=True, extra_generate_cfg=None):
        selected, metrics = self.context_policy.apply(messages, functions)
        if self.context_metrics_callback is not None:
            self.context_metrics_callback(metrics)
        return super()._call_llm(selected, functions=functions, stream=stream,
                                 extra_generate_cfg=extra_generate_cfg)
