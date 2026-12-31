# import os
# from dotenv import load_dotenv
# load_dotenv()


import json
import logging
import time
import traceback
from pathlib import Path
from contextlib import contextmanager

from jinja2 import StrictUndefined, Template
from pydantic import BaseModel

from agent_sample.exceptions import LimitsExceeded, FormatError, TimeExceeded, InterruptAgentFlow, UserInterruption


class AgentConfig(BaseModel):
    """Check the config files in minisweagent/config for example settings."""

    system_template: str
    """Template for the system message (the first message)."""
    instance_template: str
    """Template for the first user message specifying the task (the second message overall)."""
    step_limit: int = 0
    """Maximum number of steps the agent can take."""
    cost_limit: float = 3.0
    """Stop agent after exceeding (!) this cost."""
    wall_time_limit_seconds: int = 0
    """Stop agent after this many seconds of wall-clock time. 0 means no limit."""
    max_consecutive_format_errors: int = 3
    """Exit after this many format errors in a row (0 = no limit)."""
    output_path: Path | None = None
    """Save the trajectory to this path."""
    context: dict = {}
    """Context management config (see `minisweagent.context`). Compacts by default, use `{"context_class": "full"}` to always send the full history."""


class DefaultAgent:
    def __init__(self, model: Model, env: Environment, *, config_class: type = AgentConfig, **kwargs):
        """See the `AgentConfig` class for permitted keyword arguments."""
        self.config = config_class(**kwargs)
        self.messages: list[dict] = []
        self.model = model
        self.env = env
        self.extra_template_vars = {}
        self.logger = logging.getLogger("agent")
        self.cost = 0.0
        self.n_calls = 0
        self.n_consecutive_format_errors = 0
        self._start_time = time.time()


    def add_messages(self, *messages: dict) -> list[dict]:
        self.logger.debug(messages)  # set log level to debug to see
        self.messages.extend(messages)
        return list(messages)

    def handle_uncaught_exception(self, e: Exception) -> list[dict]:
        return self.add_messages(
            self.model.format_message(
                role="exit",
                content=str(e),
                extra={
                    "exit_status": type(e).__name__,
                    "submission": "",
                    "exception_str": str(e),
                    "traceback": traceback.format_exc(),
                },
            )
        )

    def _render_template(self, template: str, **kwargs) -> str:
        return Template(template, undefined=StrictUndefined).render(**self.extra_template_vars, **kwargs)

    def run(self, task: str = "", **kwargs) -> dict:
        """기본 루프. 다른 루프가 필요하면 이 메서드만 override한다"""
        self.begin(task, **kwargs)
        while not self.finished:
            with self.guard():
                self.step()
        return self.result

    # ---- run()을 조립하는 부품 ----

    def begin(self, task: str = "", **kwargs) -> None:
        """대화를 비우고 system, task 메시지를 넣는다"""
        self.extra_template_vars |= {**self.env.system_info(), "task": task, **kwargs}
        self.messages = []
        self.add_messages(
            self.model.format_message(role="system", content=self._render_template(self.config.system_template)),
            self.model.format_message(role="user", content=self._render_template(self.config.instance_template)),
        )
        # 맨 앞 n_preserved개는 항상 보내고, 그 뒤는 context_start부터 보낸다
        self.n_preserved = self.context_start = len(self.messages)

    @property
    def finished(self) -> bool:
        return self.messages[-1].get("role") == "exit"

    @property
    def result(self) -> dict:
        return self.messages[-1].get("extra", {})

    def visible_messages(self) -> list[dict]:
        """모델에 실제로 보낼 메시지. 전체 기록은 self.messages에 남는다"""
        return self.messages[: self.n_preserved] + self.messages[self.context_start :]

    @contextmanager
    def guard(self):
        """루프 한 바퀴를 감싸서 예외를 메시지로 바꾸고 기록을 저장한다"""
        try:
            yield
            self.n_consecutive_format_errors = 0  # reset on any clean step
        except FormatError as e:
            # The call was billed before parsing failed, so query() never got to charge it.
            self.cost += e.messages[0].get("extra", {}).get("cost", 0.0)
            self.n_consecutive_format_errors += 1
            self.add_messages(*e.messages)
            if 0 < self.config.max_consecutive_format_errors <= self.n_consecutive_format_errors:
                self.add_messages(
                    {
                        "role": "exit",
                        "content": "RepeatedFormatError",
                        "extra": {"exit_status": "RepeatedFormatError", "submission": ""},
                    }
                )
        except InterruptAgentFlow as e:
            self.add_messages(*e.messages)
        except Exception as e:
            self.handle_uncaught_exception(e)
            raise
        finally:
            self.save(self.config.output_path)

    def step(self) -> list[dict]:
        """Query the LM, execute actions."""
        return self.execute_actions(self.query())

    def query(self) -> dict:
        """Query the model and return model messages. Override to add hooks."""
        if 0 < self.config.step_limit <= self.n_calls or 0 < self.config.cost_limit <= self.cost:
            raise LimitsExceeded(
                {
                    "role": "exit",
                    "content": "LimitsExceeded",
                    "extra": {"exit_status": "LimitsExceeded", "submission": ""},
                }
            )
        if 0 < self.config.wall_time_limit_seconds <= int(time.time() - self._start_time):
            raise TimeExceeded(
                {
                    "role": "exit",
                    "content": "TimeExceeded",
                    "extra": {"exit_status": "TimeExceeded", "submission": ""},
                }
            )
        self.n_calls += 1
        message = self.model.query(self.visible_messages())
        self.cost += message.get("extra", {}).get("cost", 0.0)
        self.add_messages(message)
        return message

    def execute_actions(self, message: dict) -> list[dict]:
        """Execute actions in message, add observation messages, return them."""
        outputs = [self.env.execute(action) for action in message.get("extra", {}).get("actions", [])]
        return self.add_messages(*self.model.format_observation_messages(message, outputs, self.extra_template_vars))

    def serialize(self, *extra_dicts) -> dict:
        """Serialize agent state to a json-compatible nested dictionary for saving."""
        last_message = self.messages[-1] if self.messages else {}
        last_extra = last_message.get("extra", {})
        agent_data = {
            "info": {
                "model_stats": {
                    "instance_cost": self.cost,
                    "api_calls": self.n_calls,
                },
                "config": {
                    "agent": self.config.model_dump(mode="json"),
                    "agent_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                },
                "exit_status": last_extra.get("exit_status", ""),
                "submission": last_extra.get("submission", ""),
            },
            "messages": self.messages,
            "trajectory_format": "mini-swe-agent-1.1",
        }
        return agent_data
        

    def save(self, path: Path | None, *extra_dicts) -> dict:
        """Save the trajectory of the agent to a file if path is given. Returns full serialized data.
        You can pass additional dictionaries with extra data to be (recursively) merged into the output data.
        """
        data = self.serialize(*extra_dicts)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, indent=2))
        return data


from agent_sample.context_manager.compact import CompactContext
from agent_sample.context_manager.truncate import TruncateContext

class TruncateAgent(DefaultAgent):
    def run(self, task: str = "", **kwargs) -> dict:
        truncate = TruncateContext(**self.config.context)   
        self.begin(task, **kwargs)
        while not self.finished:
            with self.guard():
                truncate(self)
                self.step()
        return self.result



class CompactContextAgent(DefaultAgent):
    def run(self, task: str = "", **kwargs) -> dict:
        compact = CompactContext(**self.config.context)
        self.begin(task, **kwargs)
        while not self.finished:
            with self.guard():
                compact(self)
                self.step()
        return self.result


# class HybridAgent(DefaultAgent):
#     """처음 두 번은 자르고, 그 뒤로는 요약한다"""

#     def run(self, task: str = "", **kwargs) -> dict:
#         truncate, compact = TruncateContext(), CompactContext()
#         self.begin(task, **kwargs)
#         while not self.finished:
#             with self.guard():
#                 if truncate.n_shrinks < 2:
#                     truncate(self)
#                 else:
#                     compact(self)
#                 self.step()
#         return self.result