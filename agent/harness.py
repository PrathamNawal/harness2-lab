"""Load a harness from a folder.

A harness is everything around the model that we are allowed to change
without retraining it. Here it is one folder with four files:

    harness/
      config.json        model, effort, limits, which tools are switched on
      system_prompt.md   the agent's instructions ({store_date} is filled in)
      tools.json         tool names, descriptions and input schemas
      memory.md          lessons carried into every conversation

To try a variation, copy the folder (e.g. harness_v1/), edit it, and run
with --harness harness_v1. The self-improvement loop will do exactly that.
"""

import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_HARNESS = Path(__file__).resolve().parent.parent / "harness"


@dataclass
class Harness:
    path: Path
    config: dict
    system_prompt: str
    tools: list
    memory: str

    @property
    def name(self):
        return self.config.get("name", self.path.name)

    def render_system(self) -> str:
        text = self.system_prompt.replace("{store_date}", self.config["store_date"])
        memory = _strip_comments(self.memory)
        if self.config.get("use_memory") and memory:
            text += "\n\n## Memory (lessons from past conversations)\n" + memory
        return text

    def active_tools(self) -> list:
        enabled = set(self.config["enabled_tools"])
        return [t for t in self.tools if t["name"] in enabled]


def _strip_comments(md: str) -> str:
    import re
    return re.sub(r"<!--.*?-->", "", md, flags=re.S).strip()


def load_harness(path=DEFAULT_HARNESS) -> Harness:
    path = Path(path)
    h = Harness(
        path=path,
        config=json.loads((path / "config.json").read_text()),
        system_prompt=(path / "system_prompt.md").read_text().strip(),
        tools=json.loads((path / "tools.json").read_text()),
        memory=(path / "memory.md").read_text() if (path / "memory.md").exists() else "",
    )
    unknown = set(h.config["enabled_tools"]) - {t["name"] for t in h.tools}
    if unknown:
        raise ValueError(f"config.json enables tools with no definition in tools.json: {unknown}")
    return h
