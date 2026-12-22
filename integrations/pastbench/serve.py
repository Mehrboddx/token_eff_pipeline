"""An OpenAI-compatible chat endpoint for the acting model (Qwen/Qwen3.5-9B through transformers, greedy, thinking
off), so PAST-Bench's own chat loop (past_bench.runner.loop.run_task with OpenAICompatProvider) can drive it.

The request's tools go through the model's chat template; the reply is returned as text. The provider parses the
template's <tool_call><function=...><parameter=...> markup into tool calls itself (_extract_text_tool_calls), and
sends them back on the next turn as OpenAI tool_calls, which are turned back into the template's form here.

    python -m integrations.pastbench.serve --port 8011
"""

import argparse
import json
import threading
import time
import uuid

MAX_PROMPT = 40000  # Qwen tokens of prompt the endpoint takes
# An agent turn (a request with tools) whose prompt is over MAX_PROMPT gets an empty reply with no tool calls, which
# ends PAST-Bench's loop as "agent finished": the episode is graded on the state it reached, whatever the arm, rather
# than dropped. /v1/stats counts these. Requests without tools (the llm arm's memory writer) still get HTTP 400.


def text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "\n".join(part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text")


def template_messages(messages: list[dict]) -> list[dict]:
    """OpenAI messages to the form the Qwen3.5 chat template reads (tool-call arguments as dicts)."""
    out = []
    for message in messages:
        role = message.get("role")
        item = {"role": role, "content": text_of(message.get("content"))}
        if role == "assistant" and message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                function = call.get("function", {})
                arguments = function.get("arguments") or {}
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments) if arguments.strip() else {}
                    except json.JSONDecodeError:
                        arguments = {"arguments": arguments}
                calls.append({"type": "function", "id": call.get("id"),
                              "function": {"name": function.get("name", ""), "arguments": arguments}})
            item["tool_calls"] = calls
        if role == "tool" and message.get("tool_call_id"):
            item["tool_call_id"] = message["tool_call_id"]
        out.append(item)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--max-new", type=int, default=1536)
    args = parser.parse_args()

    import uvicorn
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse

    from integrations.amabench.local import MODEL, Model

    model = Model()
    tok, torch = model.tok, model.torch
    lock = threading.Lock()
    app = FastAPI()
    stats = {"context_full": 0}

    @app.get("/v1/stats")
    def get_stats():
        return dict(stats)

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": MODEL, "object": "model"}]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        tools = body.get("tools") or None
        text = tok.apply_chat_template(template_messages(body.get("messages", [])), tools=tools, tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        enc = tok(text, return_tensors="pt", add_special_tokens=False)
        n_prompt = enc["input_ids"].shape[1]
        if n_prompt > MAX_PROMPT and tools:
            stats["context_full"] += 1
            print(f"[serve] context full: prompt of {n_prompt} tokens over {MAX_PROMPT}, empty reply ends the episode",
                  flush=True)
            return {"id": f"chatcmpl-{uuid.uuid4().hex[:12]}", "object": "chat.completion", "created": int(time.time()),
                    "model": MODEL,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
        if n_prompt > MAX_PROMPT:
            return JSONResponse(status_code=400, content={"error": {
                "message": f"prompt of {n_prompt} tokens exceeds {MAX_PROMPT}", "type": "context_length"}})
        max_new = min(int(body.get("max_tokens") or args.max_new), args.max_new)
        with lock:
            try:
                with torch.inference_mode():
                    gen = model.model.generate(**enc.to("cuda:0"), max_new_tokens=max_new, do_sample=False,
                                               pad_token_id=tok.eos_token_id)
            except torch.cuda.OutOfMemoryError as caught:
                torch.cuda.empty_cache()
                return JSONResponse(status_code=400, content={"error": {
                    "message": f"OutOfMemoryError at {n_prompt} prompt tokens: {caught}"[:300], "type": "oom"}})
        ids = gen[0, n_prompt:]
        reply = tok.decode(ids, skip_special_tokens=True)
        if "</think>" in reply:
            reply = reply.split("</think>", 1)[1]
        return {"id": f"chatcmpl-{uuid.uuid4().hex[:12]}", "object": "chat.completion", "created": int(time.time()),
                "model": MODEL,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply.strip()},
                             "finish_reason": "length" if len(ids) >= max_new else "stop"}],
                "usage": {"prompt_tokens": n_prompt, "completion_tokens": len(ids),
                          "total_tokens": n_prompt + len(ids)}}

    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
