"""Regression tests for the MCP binding layer (issue #31).

Omitting an optional enum arg (e.g. `mode`) through tools/call must behave
exactly like its declared default, whether the client sends the arg flat,
inside `options`, as explicit null, or not at all. Exercises the real mcp
2.x lowlevel Server in-process via the official Client.
"""
import pytest

from master_fetch.server import MasterFetchServer


class _FakeResponse:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def model_dump_json(self):
        return "{}"

    def model_dump(self):
        return {}


@pytest.fixture
def spy_search(monkeypatch):
    calls = []

    async def fake_smart_search(self, query, **kwargs):
        calls.append({"query": query, **kwargs})
        return _FakeResponse()

    monkeypatch.setattr(MasterFetchServer, "smart_search", fake_smart_search)
    return calls


@pytest.mark.asyncio
async def test_omitted_mode_uses_declared_default(spy_search):
    srv = MasterFetchServer()
    await srv._dispatch("mcp_smart_search", {"query": "python tutorial", "max_results": 3})
    assert spy_search[0]["query"] == "python tutorial"
    assert spy_search[0]["max_results"] == 3
    # mode must NOT leak through as None - the method default ("auto") applies
    assert "mode" not in spy_search[0] or spy_search[0]["mode"] is not None


@pytest.mark.asyncio
async def test_null_mode_is_dropped(spy_search):
    srv = MasterFetchServer()
    await srv._dispatch("mcp_smart_search", {"query": "x", "options": {"mode": None}})
    assert "mode" not in spy_search[0]


@pytest.mark.asyncio
async def test_flat_and_options_args_both_accepted(spy_search):
    srv = MasterFetchServer()
    await srv._dispatch("mcp_smart_search", {"query": "x", "mode": "neural"})
    assert spy_search[0]["mode"] == "neural"
    await srv._dispatch("mcp_smart_search", {"query": "x", "options": {"mode": "find_similar", "url": "https://a.b/c"}})
    assert spy_search[1]["mode"] == "find_similar"
    assert spy_search[1]["url"] == "https://a.b/c"


@pytest.mark.asyncio
async def test_top_level_arg_wins_over_options(spy_search):
    srv = MasterFetchServer()
    await srv._dispatch("mcp_smart_search",
                        {"query": "x", "max_results": 9, "options": {"max_results": 3}})
    assert spy_search[0]["max_results"] == 9


@pytest.mark.asyncio
async def test_missing_query_raises_clean_error():
    srv = MasterFetchServer()
    with pytest.raises(ValueError, match="query"):
        await srv._dispatch("mcp_smart_search", {"max_results": 3})


@pytest.mark.asyncio
async def test_non_dict_arguments_raise_clean_error():
    srv = MasterFetchServer()
    with pytest.raises(ValueError, match="JSON object"):
        await srv._dispatch("mcp_smart_search", "not-a-dict")


@pytest.mark.asyncio
async def test_unknown_tool_raises_clean_error():
    srv = MasterFetchServer()
    with pytest.raises(ValueError, match="Unknown tool"):
        await srv._dispatch("mcp_nope", {})


# ── End-to-end through the real mcp 2.x Server ──────────────────────────────

@pytest.mark.asyncio
async def test_tools_call_omitted_mode_over_mcp_protocol(spy_search):
    """The reporter's exact failure: tools/call without `mode` must return a
    result, not an Internal Server Error + hang."""
    from mcp import Client

    srv = MasterFetchServer()
    async with Client(srv.build_mcp_server()) as client:
        result = await client.call_tool(
            "mcp_smart_search", {"query": "python tutorial", "max_results": 3})
    assert not result.is_error
    assert spy_search[0]["query"] == "python tutorial"
    assert "mode" not in spy_search[0] or spy_search[0]["mode"] is not None


@pytest.mark.asyncio
async def test_tools_call_null_mode_over_mcp_protocol(spy_search):
    from mcp import Client

    srv = MasterFetchServer()
    async with Client(srv.build_mcp_server()) as client:
        result = await client.call_tool(
            "mcp_smart_search", {"query": "x", "options": {"mode": None}})
    assert not result.is_error


@pytest.mark.asyncio
async def test_tools_call_error_becomes_is_error_result_not_protocol_error():
    """A tool failure must surface as is_error=True content (LLM-visible),
    not a JSON-RPC protocol error that clients raise (mcp 2.x default for
    uncaught handler exceptions)."""
    from mcp import Client

    srv = MasterFetchServer()
    async with Client(srv.build_mcp_server()) as client:
        result = await client.call_tool("mcp_smart_search", {"max_results": 3})
    assert result.is_error
    assert "query" in result.content[0].text
