"""One turn's tool calls run in the order sent: calls safe to run alongside
others go side by side, and one that changes something runs alone, after
everything before it and before everything after it."""

from __future__ import annotations

import asyncio
from typing import Any, Optional

from conftest import text_response, usage
from throukit import LocalWorkspace, ToolDef, ToolResult, ToolSource
from throukit.exceptions import ToolError
from throukit.messages import ToolUseBlock
from throukit.models.base import ModelRequest, ModelResponse
from throukit.tools.base import NOT_EXECUTED, Toolset
from throukit.workspace.tools import WorkspaceTools


def turn(*calls: tuple[str, dict[str, Any]]) -> ModelResponse:
    return ModelResponse(
        content=[ToolUseBlock(id=f"c{i}", name=n, input=a) for i, (n, a) in enumerate(calls)],
        stop_reason="tool_use",
        usage=usage(),
    )


class Logged(ToolSource):
    """``read*`` tools are safe, ``write`` is not; every call logs when it
    starts and ends, and sleeps a little so overlap shows."""

    def __init__(self, names: tuple[str, ...] = ("read1", "read2", "read3", "write")) -> None:
        self.names = names
        self.log: list[str] = []

    async def list_tools(self, context: Any = None):
        return [ToolDef(name=n, concurrency_safe=n != "write") for n in self.names]

    async def execute(self, name: str, arguments: dict[str, Any], context: Any = None):
        tag = arguments.get("tag", name)
        self.log.append(f"+{tag}")
        await asyncio.sleep(0.02)
        self.log.append(f"-{tag}")
        return ToolResult(content=tag)


def overlapped(log: list[str], a: str, b: str) -> bool:
    """Both started before either ended."""
    return max(log.index(f"+{a}"), log.index(f"+{b}")) < min(log.index(f"-{a}"), log.index(f"-{b}"))


async def test_a_write_waits_for_the_reads_before_it_and_holds_the_reads_after(make_agent):
    source = Logged()
    agent, fake = make_agent(
        [
            turn(
                ("read1", {"tag": "r1"}),
                ("read2", {"tag": "r2"}),
                ("write", {"tag": "w"}),
                ("read1", {"tag": "r3"}),
                ("read2", {"tag": "r4"}),
            ),
            text_response("done"),
        ],
        tools=[source],
    )
    result = await agent.run("go", output_type=str)
    log = source.log
    assert overlapped(log, "r1", "r2")
    assert overlapped(log, "r3", "r4")
    assert log.index("+w") > max(log.index("-r1"), log.index("-r2"))
    assert log.index("-w") < min(log.index("+r3"), log.index("+r4"))
    # Results stay in the order sent.
    assert [r.content for r in result.trajectory] == ["r1", "r2", "w", "r3", "r4"]
    sent = fake.requests[1].messages[-1].content
    assert [b.tool_use_id for b in sent] == ["c0", "c1", "c2", "c3", "c4"]


async def test_two_writes_run_one_after_the_other(make_agent):
    source = Logged()
    agent, _ = make_agent(
        [turn(("write", {"tag": "w1"}), ("write", {"tag": "w2"})), text_response("done")],
        tools=[source],
    )
    await agent.run("go", output_type=str)
    assert source.log == ["+w1", "-w1", "+w2", "-w2"]


async def test_tools_that_say_nothing_still_run_side_by_side(make_agent):
    source = Logged(names=("a", "b"))
    agent, _ = make_agent([turn(("a", {}), ("b", {})), text_response("done")], tools=[source])
    await agent.run("go", output_type=str)
    assert overlapped(source.log, "a", "b")


class PerCall(Logged):
    """``write`` with ``{"peek": true}`` only reads; a ``boom`` argument
    makes the decision itself fail."""

    def concurrency_safe(
        self, name: str, arguments: dict[str, Any], context: Any = None
    ) -> Optional[bool]:
        if arguments.get("boom"):
            raise RuntimeError("cannot tell")
        return True if arguments.get("peek") else None


async def test_a_source_decides_per_call_and_a_failure_counts_as_not_safe(make_agent):
    source = PerCall()
    agent, _ = make_agent(
        [
            turn(
                ("read1", {"tag": "r1"}),
                ("write", {"tag": "peek", "peek": True}),
                ("read2", {"tag": "r2", "boom": True}),
            ),
            text_response("done"),
        ],
        tools=[source],
    )
    await agent.run("go", output_type=str)
    log = source.log
    assert overlapped(log, "r1", "peek")
    assert log.index("+r2") > max(log.index("-r1"), log.index("-peek"))


async def test_the_per_call_decision_routes_through_several_sources(make_agent):
    first, second = PerCall(names=("write",)), Logged(names=("read1",))
    second.log = first.log  # one log for both
    agent, _ = make_agent(
        [
            turn(
                ("read1", {"tag": "r"}),
                ("write", {"tag": "peek", "peek": True}),
                ("write", {"tag": "w"}),
            ),
            text_response("done"),
        ],
        tools=[first, second],
    )
    await agent.run("go", output_type=str)
    log = first.log
    assert overlapped(log, "r", "peek")
    assert log.index("+w") > max(log.index("-r"), log.index("-peek"))


async def test_bash_then_read_in_one_turn_reads_what_bash_wrote(make_agent, tmp_path):
    ws = LocalWorkspace(tmp_path)
    agent, _ = make_agent(
        [
            turn(
                ("Bash", {"command": "sleep 0.2 && echo drawn > logo.txt", "description": "Draw"}),
                ("Read", {"path": "logo.txt"}),
            ),
            text_response("done"),
        ],
        tools=[WorkspaceTools(ws)],
        workspace=ws,
    )
    result = await agent.run("go", output_type=str)
    read = result.trajectory[1]
    assert not read.is_error
    assert "drawn" in read.content


async def test_reads_of_the_workspace_run_side_by_side():
    ws_defs = {d.name: d for d in await WorkspaceTools(LocalWorkspace("/tmp")).list_tools()}
    assert ws_defs["Read"].concurrency_safe is True
    assert {n for n, d in ws_defs.items() if not d.concurrency_safe} == {"Bash", "Write", "Edit"}


def test_the_flag_is_never_sent_to_the_model():
    request = ModelRequest(
        model="m", messages=[], tools=[ToolDef(name="w", concurrency_safe=False)]
    )
    assert "concurrency_safe" not in request.model_dump(mode="json")["tools"][0]


BROWSER = Toolset(name="browser", ordered=True)


class Browser(ToolSource):
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def list_tools(self, context: Any = None):
        return [
            ToolDef(name="click", toolset=BROWSER),
            ToolDef(name="type", toolset=BROWSER),
            ToolDef(name="save", concurrency_safe=False),
        ]

    async def execute(self, name: str, arguments: dict[str, Any], context: Any = None):
        self.calls.append(name)
        if name == "click":
            raise ToolError("click failed")
        return ToolResult(content="OK")


async def test_an_ordered_toolset_stops_at_its_first_failure_across_a_write(make_agent):
    source = Browser()
    agent, fake = make_agent(
        [turn(("click", {}), ("save", {}), ("type", {})), text_response("done")],
        tools=[source],
    )
    await agent.run("go", output_type=str)
    assert source.calls == ["click", "save"]
    results = {b.tool_use_id: b for b in fake.requests[1].messages[-1].content}
    assert (results["c2"].content, results["c2"].is_error) == (NOT_EXECUTED, True)
