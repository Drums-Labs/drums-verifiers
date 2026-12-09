"""Coordinate spaces and the shape adapter: base Qwen3.5 answers `computer_click {"x": [125, 965], "clicks": 2}` (a pair
in x, on its 0..1000 grid). The adapter rewrites the call to the tools' shape in the chat program, before the program
stores and dispatches it; `coordinates = "relative_1000"` maps the grid to the screen. Offline: a fake env and the MCP
server in memory."""
import asyncio
import json
import types

import pytest
from mcp import Client
from mcp.server.mcpserver import MCPServer

from drums_chat import program_source
from drums_verifiers import actions as A
from drums_verifiers.coords import adapt_args
from drums_verifiers.taskset import SYSTEM_PROMPT, system_prompt
from drums_verifiers.tools import ComputerConfig, ComputerToolset, DrumsState, HybridToolset

QWEN = '{"x": [125, 965], "clicks": 2}'


# --- the shape adapter -------------------------------------------------------------------------------------------------

def test_qwen_x_pair():
    args, reasons = adapt_args("click", json.loads(QWEN))
    assert args == {"x": 125, "y": 965, "clicks": 2} and reasons == ["x_pair"]
    assert json.dumps(args) == '{"x": 125, "y": 965, "clicks": 2}'        # schema order, default separators


@pytest.mark.parametrize("key", ["coordinate", "coordinates"])
def test_coordinate_key(key):
    args, reasons = adapt_args("move", {key: [10, 20]})
    assert args == {"x": 10, "y": 20} and reasons == ["coordinate_key"]
    assert adapt_args("scroll", {"amount": -3, key: [1, 2]}) == ({"x": 1, "y": 2, "amount": -3}, ["coordinate_key"])


def test_floats():
    assert adapt_args("click", {"x": [125.0, 965.0]}) == ({"x": 125, "y": 965}, ["x_pair"])
    assert adapt_args("click", {"x": [125.6, 965.5]}) == ({"x": 126, "y": 966}, ["x_pair", "rounded"])
    assert adapt_args("click", {"x": 10.5, "y": 3.2}) == ({"x": 10, "y": 3}, ["rounded"])     # Python's round()
    args = {"x": 10.0, "y": 3}                       # whole floats alone are no adaptation: the call is left as it is
    assert adapt_args("click", args) == (args, []) and adapt_args("click", args)[0] is args


def test_string_pair_in_x():
    """Qwen3.5 4B and 9B (certification 2026-12-09, 50 probes each at the recipe's temperature): {"x": "717, 683"}."""
    assert adapt_args("click", {"x": "717, 683", "y": 683, "button": "left", "clicks": 1}) == (
        {"x": 717, "y": 683, "button": "left", "clicks": 1}, ["x_string_pair"])
    assert adapt_args("click", {"x": "719, 679"}) == ({"x": 719, "y": 679}, ["x_string_pair"])
    assert adapt_args("move", {"x": "(10, 20)"}) == ({"x": 10, "y": 20}, ["x_string_pair"])
    assert adapt_args("click", {"x": "10.6, 20"}) == ({"x": 11, "y": 20}, ["x_string_pair", "rounded"])
    assert json.dumps(adapt_args("click", {"clicks": 1, "x": "717, 683"})[0]) == '{"x": 717, "y": 683, "clicks": 1}'


@pytest.mark.parametrize("args", [
    {"x": "717, 675", "y": 678}, {"x": "717"}, {"x": "1, 2, 3"}, {"x": "a, b"}, {"x": "717, 683", "y": "683"},
    {"x": "1e3, 2"}, {"x": "inf, 2"}, {"x": ""},
])
def test_string_pair_left_alone_when_ambiguous_or_odd(args):
    out, reasons = adapt_args("click", args)
    assert out is args and reasons == []


def test_drag():
    assert adapt_args("drag", {"x1": [1, 2], "x2": [3, 4]}) == ({"x1": 1, "y1": 2, "x2": 3, "y2": 4}, ["x_pair"])
    want = ({"x1": 1, "y1": 2, "x2": 3, "y2": 4}, ["coordinate_key"])
    assert adapt_args("drag", {"start_coordinate": [1, 2], "end_coordinate": [3, 4]}) == want
    assert adapt_args("drag", {"start_coordinate": [1, 2], "coordinate": [3, 4]}) == want


@pytest.mark.parametrize("tool,args", [
    ("click", {"x": 1, "y": 2, "clicks": 2}), ("click", {"x": [1, 2], "y": 3}), ("click", {"x": [1, 2, 3]}),
    ("click", {"x": [True, 2]}), ("click", {"coordinate": [1, 2], "x": 5}), ("drag", {"x1": 1, "y1": 2, "x2": 3, "y2": 4}),
    ("type_text", {"text": "[1, 2]"}), ("key", {"x": [1, 2]}),
])
def test_normal_or_other_args_are_untouched(tool, args):
    out, reasons = adapt_args(tool, args)
    assert out is args and reasons == []


# --- the relative grid -------------------------------------------------------------------------------------------------

def test_grid_to_screen():
    assert A.grid_to_screen(1000, 1000, (1920, 1080)) == (1919, 1079)
    assert A.grid_to_screen(500, 500, (1920, 1080)) == (960, 540)
    assert A.grid_to_screen(0, 0, (1920, 1080)) == (0, 0)
    with pytest.raises(A.ActionError, match=r"^coordinate \(1001, 5\) is outside the 0..1000 grid$"):
        A.grid_to_screen(1001, 5, (1920, 1080))
    with pytest.raises(A.ActionError):
        A.grid_to_screen(5, -1, (1920, 1080))


def test_pixels_mode_unchanged():
    assert A.click(640, 360, (1280, 720), (1920, 1080)) == "pyautogui.click(960, 540, clicks=1, button='left')"
    with pytest.raises(A.ActionError, match="outside the 1280x720 screenshot"):
        A.click(1000, 1000, (1280, 720), (1920, 1080))


class FakeEnv:
    def __init__(self):
        self.code = []

    def step(self, action):
        self.code.append(action["code"])
        return {"result": {"returncode": 0}}

    def screenshot(self):
        return bytes.fromhex("89504e470d0a1a0a0000000d49484452") + (1280).to_bytes(4, "big") + (720).to_bytes(4, "big")


def toolset(cls=ComputerToolset, **cfg):
    ts = cls(ComputerConfig(pause_s=0, **cfg))
    ts.state_obj = DrumsState()

    async def pull():
        return ts.state_obj
    ts._pull_state = pull
    ts.env, ts.screen, ts.transcript_on = FakeEnv(), (1920, 1080), True
    ts.frames = None
    mcp = MCPServer("computer")
    ts.register(mcp)
    return ts, mcp


async def call(mcp, name, args, meta=None):
    async with Client(mcp) as c:
        r = await c.call_tool(name, args, meta=meta)
    return r.content[0].text


@pytest.mark.parametrize("cls", [ComputerToolset, HybridToolset])
def test_relative_tools_map_to_the_screen_and_refuse_off_grid(cls, monkeypatch):
    monkeypatch.setattr(A, "observation", lambda png, obs: png)
    ts, mcp = toolset(cls, coordinates="relative_1000")
    assert asyncio.run(call(mcp, "click", {"x": 1000, "y": 500})) == "click(1000, 500, left, 1): done."
    asyncio.run(call(mcp, "move", {"x": 500, "y": 500}))
    asyncio.run(call(mcp, "drag", {"x1": 0, "y1": 0, "x2": 1000, "y2": 1000}))
    asyncio.run(call(mcp, "scroll", {"x": 500, "y": 1000, "amount": -2}))
    assert ts.env.code == ["pyautogui.click(1919, 540, clicks=1, button='left')", "pyautogui.moveTo(960, 540)",
                           "pyautogui.moveTo(0, 0); pyautogui.dragTo(1919, 1079, duration=0.5, button='left')",
                           "pyautogui.moveTo(960, 1079); pyautogui.scroll(-2)"]
    out = asyncio.run(call(mcp, "click", {"x": 1001, "y": 5}))
    assert out == "Invalid action: coordinate (1001, 5) is outside the 0..1000 grid"
    assert ts.state_obj.invalid_actions == 1 and len(ts.env.code) == 4


def test_tool_descriptions_per_space():
    def descs(**cfg):
        return {t.name: t.description for t in asyncio.run(toolset(**cfg)[1].list_tools())}
    px, rel = descs(), descs(coordinates="relative_1000")
    assert px["click"].startswith("Click at (x, y) in screenshot pixels.")
    assert px["move"] == "Move the mouse to (x, y) in screenshot pixels."
    assert rel["click"].startswith("Click at (x, y) on the 0-1000 grid.")
    assert rel["move"] == "Move the mouse to (x, y) on the 0-1000 grid."
    others = [k for k in px if k not in ("click", "move")]
    assert [px[k] for k in others] == [rel[k] for k in others]


def test_adapted_reasons_reach_the_transcript_entry(monkeypatch):
    monkeypatch.setattr(A, "observation", lambda png, obs: png)
    ts, mcp = toolset()
    asyncio.run(call(mcp, "click", {"x": 125, "y": 600, "clicks": 2}, meta={"drums_adapted": ["x_pair"]}))
    asyncio.run(call(mcp, "click", {"x": 5, "y": 5}))
    first, second = ts.state_obj.transcript
    assert first["adapted"] == ["x_pair"] and first["status"] == "ok" and "adapted" not in second


# --- the system prompt -------------------------------------------------------------------------------------------------

def test_prompt_variant():
    assert system_prompt("drums", (1280, 720)) == SYSTEM_PROMPT.format(w=1280, h=720)
    lines = system_prompt("drums", (1280, 720), "relative_1000").splitlines()
    assert lines[1] == ("Coordinates are on a 0-1000 grid over the screenshot you see: (0, 0) is the top-left corner and "
                        "(1000, 1000) the bottom-right.")
    assert lines[0] == SYSTEM_PROMPT.splitlines()[0] and lines[2:] == SYSTEM_PROMPT.splitlines()[2:]
    hy = system_prompt("hybrid", (1280, 720), "relative_1000")
    assert "0-1000 grid" in hy and "pixels" not in hy and "1280x720" in system_prompt("hybrid", (1280, 720))


# --- the chat program hook ---------------------------------------------------------------------------------------------

def program_namespace():
    src = program_source()
    ns = {"__name__": "drums_chat_program"}
    exec(compile(src, "drums_chat_program", "exec"), ns)       # the guard keeps main() from running
    return ns


def fake_completion(*calls):
    """A reply as the program's stream reader returns it (openai's ChatCompletion)."""
    from openai.types.chat import ChatCompletion
    tcs = [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": a}} for i, (n, a) in enumerate(calls)]
    return ChatCompletion.model_validate({"id": "r", "object": "chat.completion", "created": 0, "model": "m", "choices": [
        {"index": 0, "finish_reason": "tool_calls", "message": {"role": "assistant", "content": None, "tool_calls": tcs}}]})


def test_hook_rewrites_the_reply_the_program_stores_and_dispatches(capsys):
    ns = program_namespace()
    untouched = '{"x":1,"y":2}'
    comp = fake_completion(("computer_click", QWEN), ("computer_click", untouched), ("computer_type_text", '{"text": "a"}'),
                           ("computer", '{"action": "left_click", "coordinate": [1, 2]}'), ("computer_move", "not json"))

    async def vf_chat(client, model, messages, tools, **kw):
        return comp
    ns["_vf_chat"] = vf_chat
    out = asyncio.run(ns["chat"](None, "m", [], []))
    args = [c.function.arguments for c in out.choices[0].message.tool_calls]
    assert args == ['{"x": 125, "y": 965, "clicks": 2}', untouched, '{"text": "a"}',
                    '{"action": "left_click", "coordinate": [1, 2]}', "not json"]
    assert "drums-chat: adapted computer_click arguments: x_pair" in capsys.readouterr().err
    # what the program appends to its history: message.model_dump(exclude_none=True)
    stored = out.choices[0].message.model_dump(exclude_none=True)
    assert stored["tool_calls"][0]["function"]["arguments"] == '{"x": 125, "y": 965, "clicks": 2}'

    # the program dispatches json.loads(arguments); the adapted call carries its reasons in the MCP request's _meta
    seen = []

    class Server:
        async def run(self, fn):
            class C:
                async def call_tool(self, raw, arguments, meta=None):
                    seen.append((raw, arguments, meta))
                    return types.SimpleNamespace(content=[])
            return await fn(C())
    servers, dispatch = {"computer": Server()}, {"computer_click": ("computer", "click")}
    asyncio.run(ns["call_mcp"](servers, dispatch, "computer_click", json.loads(args[0])))
    asyncio.run(ns["call_mcp"](servers, dispatch, "computer_click", json.loads(untouched)))
    assert seen == [("click", {"x": 125, "y": 965, "clicks": 2}, {"drums_adapted": ["x_pair"]}),
                    ("click", {"x": 1, "y": 2}, None)]
