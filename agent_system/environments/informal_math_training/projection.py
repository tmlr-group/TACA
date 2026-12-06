# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class MathAction:
    name: str
    content: str
    start: int
    opening_end: int
    end: int


_BLOCKS = re.compile(
    r"<think>.*?(?:</think>|\Z)|</think>|<(?P<tag>python_code|answer)>(?P<body>.*?)</(?P=tag)>",
    re.DOTALL,
)
_OPENINGS = re.compile(r"<(?:python_code|answer)>")


def parse_math_action(text: str) -> tuple[MathAction | None, bool]:
    """Return the selected action, its offsets, and the single-action format flag."""
    calls = []
    answer = None
    reasoning = []
    for match in _BLOCKS.finditer(text):
        tag = match["tag"]
        if tag is None:
            if match[0] == "</think>":
                calls.clear()
                answer = None
                reasoning = [(0, match.end())]
            else:
                reasoning.append(match.span())
            continue
        action = MathAction(tag, match["body"].strip(), match.start(), match.start("body"), match.end())
        if tag == "python_code":
            calls.append(action)
        elif answer is None:
            answer = action

    pieces = []
    start = 0
    for left, right in reasoning:
        pieces.append(text[start:left])
        start = right
    pieces.append(text[start:])
    visible = " ".join(pieces)
    allow_tool = not re.search(r"\\boxed\{.*?\}", visible, re.DOTALL) and not any(
        marker in visible for marker in ("<tool_response>", "</tool_response>")
    )
    selected = calls[0] if calls and allow_tool else answer
    valid = selected is not None and len(_OPENINGS.findall(visible)) == 1
    return selected, valid


def informal_math_training_projection(actions: list[str]) -> tuple[list[str], list[int]]:
    results = []
    valids = []
    for text in actions:
        action, valid = parse_math_action(text)
        results.append(text[action.start:action.end] if action is not None else "")
        valids.append(int(valid))
    return results, valids
