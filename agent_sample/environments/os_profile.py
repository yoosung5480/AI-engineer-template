
from dataclasses import dataclass
from functools import cached_property
import platform
from pathlib import Path
import yaml
from agent_sample.tools import BASH_TOOL, POWERSHELL_TOOL

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"

"""
@cached_property
1. property: 메서드를 변수처럼 괄호 없이 씁니다. (profile.config)
2. cached: 처음 한 번만 실행하고, 결과를 저장해뒀다가 다음부터 그대로 돌려줍니다.
"""
# os_profile.py: OS별 차이는 전부 여기에
@dataclass(frozen=True)
class OSProfile:
    name: str
    tools: list[dict]
    shell: list[str]
    prompt_file: str
    prefix: str = ""

    @cached_property
    def config(self) -> dict:
        return yaml.safe_load((CONFIG_DIR / self.prompt_file).read_text(encoding="utf-8"))

    def build_argv(self, command: str) -> list[str]:
        return [*self.shell, self.prefix + command]

LINUX = OSProfile("Linux", [BASH_TOOL], ["bash", "-c"], "linux.yaml")
MACOS = OSProfile("Darwin", [BASH_TOOL], ["bash", "-c"], "macos.yaml")
WINDOWS = OSProfile(
    "Windows", [POWERSHELL_TOOL],
    ["powershell", "-NoProfile", "-NonInteractive", "-Command"], "window.yaml",
    prefix="[Console]::OutputEncoding=[Text.Encoding]::UTF8; ",
)

PROFILES = {p.name: p for p in (LINUX, MACOS, WINDOWS)}

def get_os_profile(name: str | None = None) -> OSProfile:
    """이름을 안 주면 현재 PC의 OS를 쓴다"""
    return PROFILES[name or platform.system()]
