import ast
import json
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Literal

from lobotomy.config import Config

if TYPE_CHECKING:
    from lobotomy.tokenize.tokenize_hf_stream import TokenizerAdapter


@dataclass
class TemplatingConfig(Config):
    format: Literal["text", "chat"] = "text"
    messages_field: str = "messages"
    parse_reasoning_tags: bool = False
    """Read reasoning from a leading `` thinking...`` block in assistant content."""

    reasoning_field: str | None = None
    """
    Read reasoning from a separate message field instead of from content tags.

    The field is wrapped in ``<|think|>`` and ``<|think_end|>`` and placed before the
    message content. Null or empty values mean the message has no reasoning. Only
    assistant messages may carry it. Mutually exclusive with ``parse_reasoning_tags``.
    """


class MissingTemplateTokenError(ValueError):
    pass


class ChatTemplate:
    role_tokens: ClassVar[dict[str, str]] = {
        "system": "<|im_system|>",
        "user": "<|im_human|>",
        "assistant": "<|im_model|>",
        "environment": "<|im_tool_response|>",
        "tool": "<|im_tool_response|>",
    }

    tool_tokens: ClassVar[tuple[str, ...]] = (
        "<|im_tool_response|>",
        "<|tool_call|>",
        "<|tool_name|>",
        "<|tool_name_end|>",
        "<|tool_arguments|>",
        "<|tool_call_end|>",
        "<|tool_argument|>",
        "<|tool_argument_name|>",
        "<|tool_argument_name_end|>",
        "<|tool_argument_value|>",
        "<|tool_argument_value_end|>",
        "<|tool_argument_type|>",
        "<|tool_argument_type_end|>",
        "<|tool_argument_example|>",
        "<|tool_argument_example_end|>",
        "<|tool_argument_end|>",
    )

    def __init__(self, adapter: "TokenizerAdapter", config: TemplatingConfig):
        if config.parse_reasoning_tags and config.reasoning_field is not None:
            raise ValueError(
                "Set either tokenize.templating.parse_reasoning_tags or "
                "tokenize.templating.reasoning_field, not both"
            )
        self.adapter = adapter
        self.config = config
        tokens = [self.role_tokens[role] for role in ("system", "user", "assistant")]
        tokens.append("<|im_end|>")
        if config.parse_reasoning_tags or config.reasoning_field is not None:
            tokens.extend(["<|think|>", "<|think_end|>"])
        tokens.extend(token for token in self.tool_tokens if adapter.token_to_id(token) is not None)
        self.token_ids: dict[str, int] = {}
        for token in tokens:
            token_id = adapter.token_to_id(token)
            if token_id is None or (
                not getattr(adapter, "structured_special_tokens", False)
                and list(adapter.encode_batch([token])) != [[token_id]]
            ):
                raise ValueError(f"Chat template requires a single token for {token!r}")
            self.token_ids[token] = token_id
        if len(set(self.token_ids.values())) != len(self.token_ids):
            raise ValueError("Chat control tokens must have distinct IDs")

    def _token(self, name: str) -> int:
        if name not in self.token_ids:
            raise MissingTemplateTokenError(
                f"Tool messages require {name!r}; update the tokenizer before tokenizing"
            )
        return self.token_ids[name]

    def _value(self, value) -> list[str | int]:
        if isinstance(value, (dict, list)):
            items = value.items() if isinstance(value, dict) else enumerate(value)
            return [part for name, item in items for part in self._argument(str(name), item)]
        if value is None:
            return ["null"]
        if isinstance(value, bool):
            return ["true" if value else "false"]
        return [str(value)]

    def _argument(self, name: str, value) -> list[str | int]:
        return [
            self._token("<|tool_argument|>"),
            self._token("<|tool_argument_name|>"),
            name,
            self._token("<|tool_argument_name_end|>"),
            self._token("<|tool_argument_value|>"),
            *self._value(value),
            self._token("<|tool_argument_value_end|>"),
            self._token("<|tool_argument_end|>"),
        ]

    def _definitions(self, definitions: list[dict]) -> list[str | int]:
        parts: list[str | int] = []
        for definition in definitions:
            function = definition.get("function", definition)
            parts.extend(
                [self._token("<|tool_name|>"), function["name"], self._token("<|tool_name_end|>")]
            )
            if "description" in function:
                parts.extend(["\nDescription:\n", *self._value(function["description"])])
            parameters = function.get("parameters", {})
            if not isinstance(parameters, dict):
                raise TypeError("Function parameters must be a schema object")
            properties = parameters.get("properties", {})
            if not isinstance(properties, dict):
                raise TypeError("Function parameter properties must be an object")
            parts.append(self._token("<|tool_arguments|>"))
            for name, schema in properties.items():
                parts.extend(
                    [
                        self._token("<|tool_argument|>"),
                        self._token("<|tool_argument_name|>"),
                        name,
                        self._token("<|tool_argument_name_end|>"),
                    ]
                )
                if isinstance(schema, dict):
                    if "type" in schema:
                        parts.extend(
                            [
                                self._token("<|tool_argument_type|>"),
                                *self._value(schema["type"]),
                                self._token("<|tool_argument_type_end|>"),
                            ]
                        )
                    if "description" in schema:
                        parts.extend(["\nDescription:\n", *self._value(schema["description"])])
                    for key in ("example", "examples"):
                        if key in schema:
                            parts.extend(
                                [
                                    key + ":",
                                    self._token("<|tool_argument_example|>"),
                                    *self._value(schema[key]),
                                    self._token("<|tool_argument_example_end|>"),
                                ]
                            )
                    constraints = {
                        key: value
                        for key, value in schema.items()
                        if key not in {"type", "description", "example", "examples"}
                    }
                else:
                    constraints = schema
                if constraints != {}:
                    parts.extend(["\nConstraints:\n", *self._value(constraints)])
                parts.append(self._token("<|tool_argument_end|>"))
            for label, metadata in (
                (
                    "Parameter constraints",
                    {key: value for key, value in parameters.items() if key != "properties"},
                ),
                (
                    "Function metadata",
                    {
                        key: value
                        for key, value in function.items()
                        if key not in {"name", "description", "parameters"}
                    },
                ),
                (
                    "Tool metadata",
                    {key: value for key, value in definition.items() if key != "function"}
                    if "function" in definition
                    else {},
                ),
            ):
                if metadata:
                    parts.extend(["\n" + label + ":\n", *self._value(metadata)])
        return parts

    def _calls(self, value: str) -> list[str | int]:
        parts: list[str | int] = []
        for name, arguments in parse_function_calls(value):
            parts.extend(
                [
                    self._token("<|tool_call|>"),
                    self._token("<|tool_name|>"),
                    name,
                    self._token("<|tool_name_end|>"),
                    self._token("<|tool_arguments|>"),
                ]
            )
            parts.extend(self._value(arguments))
            parts.append(self._token("<|tool_call_end|>"))
        return parts

    def prepare(self, row: dict) -> list[str | int]:
        messages = row.get(self.config.messages_field)
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"Expected a nonempty message list in {self.config.messages_field!r}")
        parts: list[str | int] = []
        for index, message in enumerate(messages):
            if not isinstance(message, dict):
                raise TypeError(f"Message {index} must be an object")
            role, content = message.get("role"), message.get("content")
            if not isinstance(role, str) or role not in self.role_tokens:
                raise ValueError(f"Message {index} has unsupported role {role!r}")
            calls = message.get("function_calls")
            functions = message.get("functions")
            if calls is not None and not isinstance(calls, str):
                raise TypeError(f"Message {index} function_calls must be a string or null")
            if calls and role != "assistant":
                raise ValueError(f"Message {index} function_calls require the assistant role")
            if functions is not None and role != "system":
                raise ValueError(f"Message {index} functions require the system role")
            reasoning_field = self.config.reasoning_field
            field_reasoning = message.get(reasoning_field) if reasoning_field is not None else None
            if field_reasoning is not None and not isinstance(field_reasoning, str):
                raise TypeError(f"Message {index} {reasoning_field} must be a string or null")
            if field_reasoning and role != "assistant":
                raise ValueError(f"Message {index} {reasoning_field} requires the assistant role")
            if content is None and (calls or functions is not None):
                content = ""
            if not isinstance(content, str):
                raise TypeError(f"Message {index} content must be a string")
            definitions = parse_functions(functions) if functions is not None else []
            if definitions:
                content = re.sub(
                    r"within <functions>\s*</functions>(?:\s+XML tags)?",
                    "in the tool definitions below",
                    content,
                )
                content = re.sub(
                    r"<function_calls>\s*</function_calls>(?:\s+XML tags)?",
                    "<|tool_call|><|tool_name|>NAME<|tool_name_end|>"
                    "<|tool_arguments|>ARGUMENTS<|tool_call_end|> delimiters",
                    content,
                )
            parts.append(self._token(self.role_tokens[role]))
            if role == "assistant" and field_reasoning:
                parts.extend(
                    [self.token_ids["<|think|>"], field_reasoning, self.token_ids["<|think_end|>"]]
                )
            if role == "assistant" and self.config.parse_reasoning_tags and (content or not calls):
                prefix_length = len(content) - len(content.lstrip())
                prefix, body = content[:prefix_length], content[prefix_length:]
                if (
                    not body.startswith("<think>")
                    or body.count("<think>") != 1
                    or body.count("</think>") != 1
                ):
                    raise ValueError(
                        f"Assistant message {index} requires one leading <think>...</think> block"
                    )
                reasoning, answer = body[len("<think>") :].split("</think>")
                parts.extend(
                    [
                        prefix.replace("\r", "").replace("\n", ""),
                        self.token_ids["<|think|>"],
                        reasoning.strip("\r\n"),
                        self.token_ids["<|think_end|>"],
                        answer.lstrip("\r\n"),
                    ]
                )
            else:
                parts.append(content)
            if definitions:
                parts.extend(self._definitions(definitions))
            if calls:
                parts.extend(self._calls(calls))
            parts.append(self.token_ids["<|im_end|>"])
        return parts

    def encode_batch(self, documents: list[list[str | int]], max_bytes: int) -> Iterator[list[int]]:
        for parts in documents:
            if sum(sys.getsizeof(part) for part in parts) > max_bytes:
                raise ValueError("Conversation exceeds tokenize.encode_batch_bytes")
        spans = [part for parts in documents for part in parts if isinstance(part, str)]
        encoded = iter(self.adapter.encode_batch(spans, max_bytes))
        for parts in documents:
            ids = []
            for part in parts:
                ids.extend(next(encoded) if isinstance(part, str) else [part])
            yield ids


def parse_functions(value: str) -> list[dict]:
    if not isinstance(value, str):
        raise TypeError("functions must be a JSON string")
    try:
        definitions = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError("functions must contain a JSON list of tool definitions") from exc
    if not isinstance(definitions, list):
        raise TypeError("functions must contain a JSON list of tool definitions")
    _validate_json_argument(definitions)
    for definition in definitions:
        if not isinstance(definition, dict):
            raise TypeError("Each function definition must be an object")
        function = definition.get("function", definition)
        if (
            not isinstance(function, dict)
            or not isinstance(function.get("name"), str)
            or not function["name"]
        ):
            raise ValueError("Each function definition requires a nonempty name")
    return definitions


class _JSONLiterals(ast.NodeTransformer):
    def visit_Name(self, node: ast.Name):
        values = {"true": True, "false": False, "null": None}
        if node.id in values:
            return ast.copy_location(ast.Constant(values[node.id]), node)
        return node


def parse_function_calls(value: str) -> list[tuple[str, dict]]:
    try:
        tree = ast.parse(value.strip(), mode="exec")
    except SyntaxError as exc:
        raise ValueError("function_calls must contain Python-style function calls") from exc
    if not tree.body:
        raise ValueError("function_calls must contain at least one call")
    result = []
    for statement in tree.body:
        if not isinstance(statement, ast.Expr) or not isinstance(statement.value, ast.Call):
            raise TypeError("function_calls only supports call expressions")
        call = statement.value
        name_parts = []
        function = call.func
        while isinstance(function, ast.Attribute):
            name_parts.append(function.attr)
            function = function.value
        if not isinstance(function, ast.Name):
            raise TypeError("Tool names must be simple or dotted names")
        name_parts.append(function.id)
        name = ".".join(reversed(name_parts))
        if call.args:
            raise ValueError(f"Tool call {name!r} requires named arguments")
        arguments = {}
        for keyword in call.keywords:
            if keyword.arg is None or keyword.arg in arguments:
                raise ValueError(f"Tool call {name!r} has unpacked or duplicate arguments")
            try:
                argument = ast.literal_eval(_JSONLiterals().visit(keyword.value))
                _validate_json_argument(argument)
            except (ValueError, TypeError) as exc:
                raise ValueError(
                    f"Tool call {name!r} argument {keyword.arg!r} must be a JSON-compatible literal"
                ) from exc
            arguments[keyword.arg] = argument
        result.append((name, arguments))
    return result


def _validate_json_argument(value):
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("JSON object keys must be strings")
        for item in value.values():
            _validate_json_argument(item)
    elif isinstance(value, list):
        for item in value:
            _validate_json_argument(item)
    elif value is not None and not isinstance(value, (str, int, float, bool)):
        raise TypeError("Arguments must be JSON-compatible literals")
    json.dumps(value, allow_nan=False)
