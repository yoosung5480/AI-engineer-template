import subprocess
import os
import signal

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel

from agent_sample.environments.os_profile import OSProfile, get_os_profile
from agent_sample.exceptions import Submitted

SUBMIT_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


class EnvironmentConfig(BaseModel):
    cwd: str = ""
    env: dict[str, str] = {}
    timeout: int = 30

class Environment(ABC):
    config_class: type[EnvironmentConfig] = EnvironmentConfig
    os_name: str | None = None  # None이면 현재 PC의 OS
    config : EnvironmentConfig
    os_profile: OSProfile

    def __init__(self, *, os_profile: OSProfile | None = None, **kwargs):
        self.config = self.config_class(**kwargs)
        self.os_profile = get_os_profile(self.os_name)

    @property
    def tools(self) -> list[dict]:
        return self.os_profile.tools

    @abstractmethod
    def system_info(self) -> dict[str, str]:
        """프롬프트에 넣을 system, release, version, machine"""

    @abstractmethod
    def _run(self, action: dict, cwd: str, timeout: int) -> subprocess.CompletedProcess[str]:
        """run actual command"""

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        try:
            result = self._run(action, cwd or self.config.cwd, timeout or self.config.timeout)
            output = {"output": result.stdout, "returncode": result.returncode, "exception_info": ""}
        except Exception as e:
            raw = getattr(e, "output", None) or ""
            output = {
                "output": raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw,
                "returncode": -1,
                "exception_info": f"An error occurred while executing the command: {e}",
                "extra": {"exception_type": type(e).__name__, "exception": str(e)},
            }
        self._check_finished(output)
        return output

    def _check_finished(self, output: dict):
            """Raises Submitted if the output indicates task completion."""
            lines = output.get("output", "").lstrip().splitlines(keepends=True)
            if lines and lines[0].strip() == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" and output["returncode"] == 0: 
                submission = "".join(lines[1:])
                raise Submitted(
                    {
                        "role": "exit",
                        "content": submission,
                        "extra": {"exit_status": "Submitted", "submission": submission},
                    }
                )
        
    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "environment": self.config.model_dump(mode="json"),
                    "environment_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                }
            }
        }



def run_command(command: str, cwd: str, env: dict[str, str], timeout: int) -> subprocess.CompletedProcess[str]:
    """Like subprocess.run, but kills the whole process group on timeout so no children are orphaned."""
    process = subprocess.Popen(
        command,
        text=True,
        cwd=cwd,
        env=env,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=os.name == "posix",
    )
    try:
        stdout, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL) if os.name == "posix" else process.kill()
        stdout, _ = process.communicate()
        raise subprocess.TimeoutExpired(command, timeout, output=stdout)
    return subprocess.CompletedProcess(command, process.returncode, stdout=stdout)