from rich.console import Console, Group
from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text

console = Console()


def shorten(text, max_lines=10, max_chars=600):
    """빈 줄을 빼고, 길면 자른다"""
    full = "\n".join(line for line in text.splitlines() if line.strip())
    short = "\n".join(full.splitlines()[:max_lines])[:max_chars]
    return short if short == full else short + "\n... (생략)"


def show_response(response):
    """LLM 응답 한 번을 상자 하나로 보여준다"""
    parts = [Text(shorten(response.text) or "(텍스트 없음)")]

    for tc in response.tool_calls:
        parts.append(Text(f"\n🔧 {tc['name']}", style="bold yellow"))
        parts.append(Syntax(str(tc["args"].get("command", tc["args"])), "bash", word_wrap=True))

    if not response.tool_calls:
        parts.append(Text("\n⚠ tool 호출 없음", style="bold red"))

    usage = response.usage_metadata or {}
    stop_reason = response.response_metadata.get("stop_reason")
    console.print(Panel(
        Group(*parts),
        title="🤖 assistant",
        subtitle=f"{stop_reason} · in {usage.get('input_tokens')} / out {usage.get('output_tokens')}",
        border_style="cyan" if response.tool_calls else "red",
    ))