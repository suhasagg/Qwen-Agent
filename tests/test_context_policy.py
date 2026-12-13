import pytest

from qwen_agent.agents.context_policy import ContextBudgetExceeded, ContextPolicy
from qwen_agent.llm.schema import ASSISTANT, FUNCTION, SYSTEM, USER, ContentItem, FunctionCall, Message


def _messages():
    return [
        Message(role=SYSTEM, content='rules'),
        Message(role=USER, content='older question'),
        Message(role=ASSISTANT, content='', function_call=FunctionCall(name='lookup', arguments='{}'),
                extra={'function_id': '1'}),
        Message(role=FUNCTION, name='lookup', content='result' * 40, extra={'function_id': '1'}),
        Message(role=USER, content=[ContentItem(text='current'), ContentItem(image='https://example.com/a.png')]),
    ]


def test_budget_drops_entire_old_tool_turn_and_preserves_multimodal():
    messages = _messages()
    policy = ContextPolicy(10000, count_tokens=len)
    limit = policy._message_cost([messages[0], messages[-1]])
    selected, metrics = ContextPolicy(limit, count_tokens=len).apply(messages)
    assert selected == [messages[0], messages[-1]]
    assert metrics.dropped_turns == 1
    assert metrics.retained_tokens <= limit
    assert metrics.original_tokens > metrics.retained_tokens
    assert selected[-1].content[1].image == messages[-1].content[1].image
    assert len(messages) == 5


def test_preserves_tool_pair_when_budget_allows():
    messages = _messages()
    selected, metrics = ContextPolicy(10000, count_tokens=len).apply(messages)
    assert selected == messages
    assert selected[2].extra == selected[3].extra
    assert metrics.dropped_turns == 0


def test_mandatory_context_and_tool_budget_fail_explicitly():
    with pytest.raises(ContextBudgetExceeded):
        ContextPolicy(10, count_tokens=len).apply(_messages())
    with pytest.raises(ContextBudgetExceeded):
        ContextPolicy(10000, count_tokens=len, max_tool_tokens=1).apply(
            _messages(), [{'name': 'lookup'}])


def test_priority_retains_relevant_turn_before_recent_turn():
    messages = [Message(role=USER, content='important'), Message(role=USER, content='irrelevant'),
                Message(role=USER, content='latest')]
    policy = ContextPolicy(10000, count_tokens=len)
    budget = policy._message_cost([messages[0], messages[-1]])
    selected, _ = ContextPolicy(budget, count_tokens=len,
                                priority=lambda turn, latest: int(turn[0].content == 'important')).apply(messages)
    assert selected == [messages[0], messages[-1]]
