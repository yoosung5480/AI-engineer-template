import logging
import os
import platform
import shlex
import subprocess
import uuid
from typing import Any

from pydantic import BaseModel

from agent_sample.exceptions import Submitted
from agent_sample.environments.base import Environment, EnvironmentConfig, run_command


class DockerEnvironmentConfig(EnvironmentConfig):
    image: str
    cwd: str = "/"  # 부모의 기본값을 덮어쓴다
    forward_env: list[str] = []
    """Environment variables to forward to the container.
    Variables are only forwarded if they are set in the host environment.
    In case of conflict with `env`, the `env` variables take precedence.
    """
    executable: str = os.getenv("MSWEA_DOCKER_EXECUTABLE", "docker")
    """Path to the docker/container executable."""
    run_args: list[str] = ["--rm"]
    """Additional arguments to pass to the docker/container executable.
    Default is ["--rm"], which removes the container after it exits.
    """
    container_timeout: str = "2h"
    """Max duration to keep container running. Uses the same format as the sleep command."""
    pull_timeout: int = 120
    """Timeout in seconds for pulling images."""
    interpreter: list[str] = ["bash", "-lc"]
    """Interpreter to use to execute commands. Default is ["bash", "-lc"].
    The actual command will be appended as argument to this. Override this to e.g., modify shell flags
    (e.g., to remove the `-l` flag to disable login shell) or to use python instead of bash to interpret commands.
    """


class DockerEnvironment(Environment):
    config_class = DockerEnvironmentConfig
    os_name = "Linux"


    def __init__(self, *, logger: logging.Logger | None = None, **kwargs):
        self.logger = logger or logging.getLogger("agent.environment")
        self.container_id: str | None = None
        super().__init__(**kwargs)
        self._start_container()

    def system_info(self):
        result = self._run(
            {"command": "uname -s; uname -r; uname -v; uname -m"},
            self.config.cwd, self.config.timeout,
        )
        return dict(zip(["system", "release", "version", "machine"], result.stdout.splitlines()))


    def _start_container(self):
        """Start the Docker container and return the container ID."""
        container_name = f"minisweagent-{uuid.uuid4().hex[:8]}"
        cmd = [
            self.config.executable,
            "run",
            "-d",
            "--name",
            container_name,
            "-w",
            self.config.cwd,
            *self.config.run_args,
            self.config.image,
            "sleep",
            self.config.container_timeout,
        ]
        self.logger.debug(f"Starting container with command: {shlex.join(cmd)}")
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=self.config.pull_timeout,  # docker pull might take a while
            check=True,
        )
        self.logger.info(f"Started container {container_name} with ID {result.stdout.strip()}")
        self.container_id = result.stdout.strip()

    
    
    def _run(self, action, cwd, timeout):
        cmd = [self.config.executable, "exec", "-w", cwd]
        for key in self.config.forward_env:
            if (value := os.getenv(key)) is not None:
                cmd += ["-e", f"{key}={value}"]
        for key, value in self.config.env.items():
            cmd += ["-e", f"{key}={value}"]
        cmd += [self.container_id, *self.config.interpreter, action["command"]]
        return run_command(cmd, os.getcwd(), dict(os.environ), timeout)  # local.py에서 import



    def cleanup(self):
        """Stop and remove the Docker container."""
        # 이 명령은 컨테이너 안(Linux)이 아니라 호스트에서 실행된다.
        # shell=True는 OS마다 셸(cmd.exe/sh) 문법이 달라 Windows에서 깨지므로, 셸 없이 리스트로 넘긴다.
        if getattr(self, "container_id", None) is not None:  # __init__이 일찍 실패하면 없을 수 있음
            subprocess.Popen(
                [self.config.executable, "rm", "-f", self.container_id],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            self.container_id = None  # __del__에서 중복 실행 방지
    def __del__(self):
        """Cleanup container when object is destroyed."""
        self.cleanup()