

import subprocess
import os
from typing import Any
import signal
import platform
from pydantic import BaseModel

from agent_sample.exceptions import Submitted
from agent_sample.environments.base import EnvironmentConfig, Environment, run_command

COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT="COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

SHELLS = {
    "bash": lambda command: ["bash", "-c", command],
    "powershell": lambda command: [
        "powershell", "-NoProfile", "-NonInteractive", "-Command",
        "[Console]::OutputEncoding=[Text.Encoding]::UTF8; " + command,
    ],
}
    
class LocalEnvironmentConfig(EnvironmentConfig):
    pass


class LocalEnvironment(Environment):

    def system_info(self):
        return platform.uname()._asdict()
    
    def _run(self, action, cwd, timeout):
        argv = self.os_profile.build_argv(action["command"])
        return run_command(argv, cwd or os.getcwd(), os.environ | self.config.env, timeout)

    
    


