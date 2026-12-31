from agent_sample.context_manager.basic_manager import (
    ContextConfig,
    ContextManager,
    estimate_tokens,
    is_assistant_message,
)


def find_truncation_start(messages: list[dict], start: int, budget_tokens: int) -> int | None:
    """budget_tokens 안에 들어오도록 어디서부터 남길지 찾는다. 버릴 게 없으면 None

    tool 호출과 결과가 떨어지지 않게 항상 assistant 메시지에서 자른다.
    마지막 턴은 예산을 넘어도 남긴다.
    """
    candidates = [i for i in range(start, len(messages)) if is_assistant_message(messages[i])]
    if not candidates:
        return None
    cut = candidates[-1]
    kept_tokens = sum(estimate_tokens(m) for m in messages[cut:])
    for prev, current in zip(reversed(candidates[:-1]), reversed(candidates[1:])):
        kept_tokens += sum(estimate_tokens(m) for m in messages[prev:current])
        if kept_tokens > budget_tokens:
            break
        cut = prev
    return cut if cut > start else None


class TruncateContextConfig(ContextConfig):
    keep_ratio: float = 0.5
    """줄일 때 context window의 이 비율만큼 최근 턴을 남긴다"""


class TruncateContext(ContextManager):
    """system과 task는 두고 오래된 턴부터 버린다"""

    config_class = TruncateContextConfig

    def _shrink(self, agent, messages: list[dict]) -> int | None:
        budget_tokens = int(self.config.keep_ratio * agent.model.context_window)
        return find_truncation_start(agent.messages, agent.context_start, budget_tokens)