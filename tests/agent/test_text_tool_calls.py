"""Tests for extract_text_tool_calls in agent/message_sanitization.py.

Verifies fallback recovery for tool calls emitted as text/JSON/XML by local models
(Ollama, llama.cpp, vLLM, LM Studio).
"""

from agent.message_sanitization import extract_text_tool_calls


class TestExtractTextToolCalls:
    def test_plain_json_object(self):
        content = '{"name": "terminal", "arguments": {"command": "date"}}'
        calls = extract_text_tool_calls(content, valid_tool_names={"terminal"})
        assert calls is not None
        assert len(calls) == 1
        assert calls[0].function.name == "terminal"
        assert calls[0].function.arguments == '{"command": "date"}'
        assert calls[0].type == "function"
        assert calls[0].id.startswith("call_")

    def test_plain_json_with_parameters_key(self):
        content = '{"name": "terminal", "parameters": {"command": "date"}}'
        calls = extract_text_tool_calls(content, valid_tool_names={"terminal"})
        assert calls is not None
        assert len(calls) == 1
        assert calls[0].function.name == "terminal"
        assert calls[0].function.arguments == '{"command": "date"}'

    def test_xml_tool_call_tag(self):
        content = (
            "I will check the date.\n"
            "<tool_call>\n"
            '{"name": "terminal", "arguments": {"command": "date"}}\n'
            "</tool_call>"
        )
        calls = extract_text_tool_calls(content, valid_tool_names={"terminal"})
        assert calls is not None
        assert len(calls) == 1
        assert calls[0].function.name == "terminal"
        assert calls[0].function.arguments == '{"command": "date"}'

    def test_multiple_xml_tool_calls(self):
        content = (
            "<tool_call>\n"
            '{"name": "terminal", "arguments": {"command": "echo 1"}}\n'
            "</tool_call>\n"
            "<tool_call>\n"
            '{"name": "terminal", "arguments": {"command": "echo 2"}}\n'
            "</tool_call>"
        )
        calls = extract_text_tool_calls(content, valid_tool_names={"terminal"})
        assert calls is not None
        assert len(calls) == 2
        assert calls[0].function.arguments == '{"command": "echo 1"}'
        assert calls[1].function.arguments == '{"command": "echo 2"}'

    def test_markdown_code_block(self):
        content = (
            "```json\n"
            '{"name": "terminal", "arguments": {"command": "date"}}\n'
            "```"
        )
        calls = extract_text_tool_calls(content, valid_tool_names={"terminal"})
        assert calls is not None
        assert len(calls) == 1
        assert calls[0].function.name == "terminal"
        assert calls[0].function.arguments == '{"command": "date"}'

    def test_tool_name_repair(self):
        content = '{"name": "Run", "arguments": {"command": "date"}}'
        repair_map = {"Run": "terminal", "bash": "terminal"}
        calls = extract_text_tool_calls(
            content,
            valid_tool_names={"terminal"},
            repair_fn=lambda name: repair_map.get(name),
        )
        assert calls is not None
        assert len(calls) == 1
        assert calls[0].function.name == "terminal"
        assert calls[0].function.arguments == '{"command": "date"}'

    def test_invalid_tool_name_rejected_when_valid_names_passed(self):
        content = '{"name": "unknown_tool", "arguments": {"x": 1}}'
        calls = extract_text_tool_calls(content, valid_tool_names={"terminal"})
        assert calls is None

    def test_regular_chat_text_ignored(self):
        assert extract_text_tool_calls("Hello, how can I help you today?") is None
        assert extract_text_tool_calls("The date is Tuesday, August 18, 2026.") is None
        assert extract_text_tool_calls("{Not a valid json}") is None

    def test_malformed_json_arguments_repair(self):
        # Trailing comma in JSON should be repaired by _repair_tool_call_arguments
        content = '{"name": "terminal", "arguments": {"command": "date",}}'
        calls = extract_text_tool_calls(content, valid_tool_names={"terminal"})
        assert calls is not None
        assert len(calls) == 1
        assert calls[0].function.name == "terminal"

    def test_empty_and_none_inputs(self):
        assert extract_text_tool_calls(None) is None
        assert extract_text_tool_calls("") is None
        assert extract_text_tool_calls("   ") is None
        assert extract_text_tool_calls(123) is None  # type: ignore[arg-type]
