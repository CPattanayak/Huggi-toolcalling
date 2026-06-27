"""
Single-prompt-in, tool-call-out LangGraph pipeline, using LangGraph's
prebuilt ToolNode for execution.

IMPORTANT: we do NOT rely on ChatHuggingFace.bind_tools() to inject tool
schemas into the prompt for local pipeline-backed models -- depending on the
installed langchain_huggingface version it does not reliably forward
`tools=` into the templated prompt actually sent to generate(), which means
the model never even sees the tool definitions and can never emit a tool
call no matter how it was fine-tuned. Instead we:

  1. build the chat prompt ourselves with
     tokenizer.apply_chat_template(messages, tools=TOOL_SCHEMAS, ...)
  2. generate raw text
  3. parse Qwen's native <tool_call>{...}</tool_call> output into a real
     AIMessage with .tool_calls set
  4. hand that off to LangGraph's tools_condition / ToolNode as normal

This is exactly the format the QLoRA adapter in finetune/qlora_train.py is
trained to produce, so what's trained is what's parsed.
"""
import json
import re
from typing import Optional

from langchain_core.messages import AIMessage, SystemMessage, HumanMessage, ToolCall
from langgraph.graph import StateGraph, MessagesState, END
from langgraph.prebuilt import ToolNode, tools_condition

from agent.tools import TOOLS, TOOLS_BY_NAME

DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"  # small + cheap; swap for any causal LM

SYSTEM_PROMPT = """You are a tool-calling assistant for a user-record system.
You MUST respond by calling exactly one of the available tools:
- create_user: prompt says add/create/register/insert a user.
- search_user: prompt says search/find/look up/show/get/list users.
- update_user: prompt says update/change/modify/edit a user's field(s)
  (lookup_* args identify the existing record, new_* args are the values to change to).
Only pass argument values explicitly present in the prompt; never invent values.
"""

# Tool schemas in OpenAI-function-style JSON, matching agent/tools.py exactly.
# Passed explicitly into apply_chat_template -- this is the only way the
# model actually sees them, so it must match what build_graph() uses below
# AND what finetune/qlora_train.py trains against.
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "create_user",
            "description": "Create a new user record.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"}, "address": {"type": "string"},
                    "email": {"type": "string"}, "phone": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_user",
            "description": "Search/find/look up/show users by any combination of fields.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"}, "name": {"type": "string"},
                    "address": {"type": "string"}, "email": {"type": "string"},
                    "phone": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_user",
            "description": "Update/change/modify/edit an existing user's field(s).",
            "parameters": {
                "type": "object",
                "properties": {
                    "lookup_id": {"type": "integer"}, "lookup_name": {"type": "string"},
                    "lookup_address": {"type": "string"}, "lookup_email": {"type": "string"},
                    "lookup_phone": {"type": "string"}, "new_name": {"type": "string"},
                    "new_address": {"type": "string"}, "new_email": {"type": "string"},
                    "new_phone": {"type": "string"},
                },
            },
        },
    },
]

# Qwen2.5 emits tool calls wrapped like: <tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def _parse_tool_calls(raw_text: str) -> list:
    calls = []
    for i, match in enumerate(_TOOL_CALL_RE.finditer(raw_text)):
        try:
            obj = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        name = obj.get("name")
        args = obj.get("arguments", {})
        if isinstance(args, str):  # tolerate a stringified-JSON fallback
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        if name in TOOLS_BY_NAME:
            calls.append(ToolCall(name=name, args=args, id=f"call_{i}"))
    return calls


def build_graph(model=None, tokenizer=None, model_name: str = DEFAULT_MODEL_NAME):
    """
    Build the compiled LangGraph app. Pass a preloaded (model, tokenizer) -
    e.g. the QLoRA-fine-tuned model loaded from a Modal Volume - to reuse it,
    otherwise a fresh small HF model is loaded.
    """
    if model is None or tokenizer is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)

    import torch

    def call_model(state: MessagesState) -> MessagesState:
        # Build chat history as plain dicts for apply_chat_template.
        chat = []
        for m in state["messages"]:
            role = {"system": "system", "human": "user", "ai": "assistant"}.get(m.type, m.type)
            chat.append({"role": role, "content": m.content})

        prompt_text = tokenizer.apply_chat_template(
            chat, tools=TOOL_SCHEMAS, tokenize=False, add_generation_prompt=True,
        )
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs, max_new_tokens=200, do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        raw_text = tokenizer.decode(new_tokens, skip_special_tokens=True)

        tool_calls = _parse_tool_calls(raw_text)
        ai_message = AIMessage(content="" if tool_calls else raw_text, tool_calls=tool_calls)
        return {"messages": [ai_message]}

    tool_node = ToolNode(TOOLS)

    graph = StateGraph(MessagesState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", tool_node)

    graph.set_entry_point("agent")
    # tools_condition inspects the last message: routes to "tools" if it has
    # tool_calls, otherwise straight to END.
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", END)  # single tool call per prompt; no loop-back needed

    compiled = graph.compile()

    def run(prompt: str) -> dict:
        """Convenience wrapper: prompt in, structured tool-call result out."""
        out = compiled.invoke({
            "messages": [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)]
        })
        messages = out["messages"]
        ai_msg = next((m for m in messages if getattr(m, "tool_calls", None)), None)
        tool_msgs = [m for m in messages if m.__class__.__name__ == "ToolMessage"]

        if ai_msg is None or not tool_msgs:
            last = messages[-1]
            return {"error": f"Model did not produce a tool call. Last message: {getattr(last, 'content', last)}"}

        call = ai_msg.tool_calls[0]
        return {
            "tool_used": call["name"],
            "arguments": call["args"],
            "output": tool_msgs[0].content,
        }

    compiled.run = run  # attach helper for callers (e.g. modal_app.py)
    return compiled


if __name__ == "__main__":
    # local smoke tests (requires DATABASE_URL env var)
    app = build_graph()
    for p in [
        "add user chandan, email chandan@x.com, phone 9876543210",
        "search by name chandan",
        "update user with email chandan@x.com, set phone to 9999999999",
    ]:
        print(p, "->", app.run(p))
