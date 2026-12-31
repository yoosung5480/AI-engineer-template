from agent_sample.context_manager.basic_manager import ContextConfig, ContextManager

DEFAULT_PROMPT_TEMPLATE = """\
Your context window is almost full, so the conversation so far will be replaced by a summary that you write now.
Write a detailed summary that allows you to continue working on the task without repeating any work that \
has already been done. It should be detailed enough to answer specific questions about what you did, \
what you found out, and why.

Organize your summary into these sections:

1. Task: what you were asked to do, including all requirements and constraints.
2. Approach: your overall plan and how you have gone about it so far.
3. Key decisions: important choices you made, alternatives you considered, and why you rejected them.
4. Files: every file you created, modified, or inspected (with full paths) and what changed in each.
5. Code details: relevant functions, classes, variables, and commands, and what they do.
6. Important outputs: command outputs, test results, and other observations you will need later.
7. Errors: problems you ran into and how you resolved them (or that they are still unresolved).
8. Current state and next steps: where you are now, what remains to be done, and what to do next.

Respond with the summary only. Do not call any tools.\
"""

DEFAULT_SUMMARY_TEMPLATE = """\
[Context compaction] Your earlier work on this task was replaced by the summary below to free up \
context space. The task description above still applies, and the state of the environment (files, \
installed packages, etc.) is unchanged. Continue working on the task from where you left off.

<summary>
{{ summary }}
</summary>\
"""


class CompactContextConfig(ContextConfig):
    prompt_template: str = DEFAULT_PROMPT_TEMPLATE
    """모델에게 요약을 요청하는 메시지"""
    summary_template: str = DEFAULT_SUMMARY_TEMPLATE
    """이전 대화 대신 남는 메시지"""


class CompactContext(ContextManager):
    """system과 task 뒤의 대화를 모델이 쓴 요약으로 바꾼다"""

    config_class = CompactContextConfig

    def _shrink(self, agent, messages: list[dict]) -> int | None:
        request = agent.model.format_message(role="user", content=agent._render_template(self.config.prompt_template))
        response = agent.model.query_text([*messages, request])
        agent.n_calls += 1
        agent.cost += response.get("extra", {}).get("cost", 0.0)

        summary = (response.get("content") or "").strip()
        if not summary:
            agent.logger.warning("Model returned an empty summary, skipping compaction")
            return None

        summary_index = len(agent.messages)
        agent.add_messages(
            agent.model.format_message(
                role="user",
                content=agent._render_template(self.config.summary_template, summary=summary),
                extra={
                    "compaction": {
                        "replaced_messages": [agent.context_start, summary_index],
                        "request": request,
                        "response": response,
                    }
                },
            )
        )
        return summary_index