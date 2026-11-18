"""Check the configured model's real tool calling before starting a benchmark."""

import asyncio
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from inspect_ai.model import ChatMessageUser, GenerateConfig, execute_tools, get_model
from inspect_ai.tool import tool

from agent_evals.runner import parser, write_json


@tool
def endpoint_probe():
    async def execute(text: str) -> str:
        """Echo a string to verify tool execution.

        Args:
            text: Text to echo.
        """
        return text
    return execute


async def probe(args) -> int:
    output = args.output or Path("results/validation/model-probe.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "kind": "model_tool_call_connectivity_probe",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "inspect_model": args.model,
        "endpoint": args.model_base_url,
        "model_args": args.model_args,
        "agent_performance": False,
        "tool_called": False,
    }
    messages = [ChatMessageUser(content="Call endpoint_probe with text endpoint-ok. After the tool returns, reply endpoint-ok.")]
    tools = [endpoint_probe()]
    try:
        model = get_model(args.model, base_url=args.model_base_url,
                          config=GenerateConfig(max_tokens=1024, timeout=90, max_retries=1),
                          **args.model_args)
        for _ in range(3):
            response = await model.generate(messages, tools=tools)
            messages.append(response.message)
            result["served_model"] = response.model
            if response.message.tool_calls:
                tool_result = await execute_tools(messages, tools)
                messages.extend(tool_result.messages)
                result["tool_called"] = any(m.role == "tool" and not m.error for m in tool_result.messages)
            else:
                result["completion"] = response.completion
                break
        result["status"] = "success" if result["tool_called"] and "endpoint-ok" in result.get("completion", "") else "error"
    except Exception as exc:
        result.update(status="error", error=f"{type(exc).__name__}: {exc}")
    write_json(output, result)
    print(f"Model probe: {result['status']}; saved {output}")
    if result.get("error"):
        print(result["error"])
    return 0 if result["status"] == "success" else 1


def main() -> None:
    load_dotenv()
    options = parser()
    args = options.parse_args()
    if not args.model:
        options.error("a model probe requires --model or INSPECT_EVAL_MODEL")
    raise SystemExit(asyncio.run(probe(args)))


if __name__ == "__main__":
    main()
