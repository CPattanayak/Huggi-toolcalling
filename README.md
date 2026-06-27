# Agentic User-Record System (HuggingFace + LangGraph + Modal + QLoRA)

A low-cost template: a small HF model (`Qwen/Qwen2.5-0.5B-Instruct`, ~0.5B params)
parses natural-language instructions inside a LangGraph state machine, which then
calls dynamic, parameterized SQLAlchemy queries against Postgres for create /
search / update on `name, address, email, phone`. Everything is exposed as
GET/POST/PUT endpoints on Modal, with the QLoRA fine-tuned adapter persisted on a
Modal Volume and reloaded at container startup (no re-training per request).

## Layout
```
db/
  models.py     SQLAlchemy User model (name, address, email, phone)
  session.py    lazy engine/session init (reads DATABASE_URL)
  crud.py       dynamic query builder: ANY combo of fields for search/update
agent/
  tools.py      LangChain @tool defs: create_user / search_user / update_user
                (the only things the LLM may call; each runs parameterized SQL)
  graph.py      LangGraph: agent (manually applies tokenizer's chat template with
                tools=TOOL_SCHEMAS, parses Qwen's <tool_call> output into a real
                AIMessage.tool_calls) -> tools_condition -> ToolNode -> END.
                NOTE: deliberately does NOT use ChatHuggingFace.bind_tools() --
                it does not reliably forward `tools=` into the generated prompt
                for local pipeline-backed models, which silently produces zero
                tool calls. Building the prompt ourselves guarantees the model
                actually sees the tool schemas.
finetune/
  qlora_train.py  Modal GPU job: QLoRA + TRL SFTTrainer -> saves adapter to Volume.
                  Trains on the exact same tool_calls chat format graph.py parses
                  (arguments kept as a dict, not pre-JSON-encoded -- the chat
                  template does that serialization itself).
modal_app.py    Modal app: AgentService (preloads model+adapter) + REST endpoints
```

## 1. Set up Postgres + secret
```bash
modal secret create postgres-secret DATABASE_URL=postgresql://user:pass@host:5432/dbname
```

## 2. (Optional) Fine-tune the intent parser with QLoRA + TRL SFTTrainer
```bash
modal run finetune/qlora_train.py
```
Runs on an L4 GPU with a 4-bit (NF4) quantized base model + LoRA adapters via
`trl.SFTTrainer`, which handles prompt formatting/masking and sequence
packing automatically -- fewer wasted tokens per batch than a hand-rolled
`Trainer` loop, so less GPU time for the same number of examples.

The training set isn't hand-written: `build_dataset()` programmatically
enumerates every field permutation/combination (single field, pairs, triples,
all four) across create_user/search_user/update_user, each rendered with
several phrasings -- ~300+ examples instead of a handful. Each example is
formatted as a real chat with a native `tool_calls` assistant turn via
`tokenizer.apply_chat_template(..., tools=TOOL_SCHEMAS)` -- the exact format
`ChatHuggingFace.bind_tools` + LangGraph's `ToolNode` use at inference time in
`agent/graph.py`, so what's trained is what's served. A 0.5B model has little
capacity to infer correct tool selection from a few examples, so it needs
that breadth far more than a larger model would. Swap in real labeled
prompts by editing `build_dataset()` / the `*_TEMPLATES` lists.

Adapter is committed to the `qlora-adapter-vol` Modal Volume at
`/vol/adapter/qlora-adapter`.

## 3. Deploy
```bash
modal deploy modal_app.py
```
On container start, `AgentService.load()` loads the base model and, if present,
the adapter from the same volume -- so fine-tuning happens once, serving reuses
the saved weights indefinitely (re-run step 2 any time to refresh the adapter).

## 4. Endpoints
- `POST /create` `{"name": "...", "address": "...", "email": "...", "phone": "..."}`
- `GET /search?name=...&phone=...` -- pass any subset of `id,name,address,email,phone`
- `PUT /update` `{"lookup": {"email": "x@y.com"}, "data": {"phone": "999...", "address": "..."}}`
  -- `lookup` and `data` each accept any combination of fields
- **`POST /agent` -- single natural-language entry point**:
  ```json
  {"prompt": "add user chandan, email chandan@x.com, phone 9876543210"}
  {"prompt": "search by name chandan and phone 987"}
  {"prompt": "update user with email chandan@x.com, set phone to 9999999999"}
  ```
  The LLM (see `agent/tools.py` for the exact tool schemas) reads the prompt and
  picks exactly **one** tool -- `create_user`, `search_user`, or `update_user` --
  along with its arguments. `agent/graph.py` builds the chat prompt itself via
  `tokenizer.apply_chat_template(..., tools=TOOL_SCHEMAS)`, generates, and parses
  Qwen's native `<tool_call>{...}</tool_call>` output into a real `AIMessage`
  with `.tool_calls` set, then hands off to LangGraph's prebuilt
  `tools_condition -> ToolNode` for actual execution. Each tool runs the same
  dynamic, parameterized SQLAlchemy query from `db/crud.py`. The response echoes
  which tool was used and with what arguments, alongside the result, e.g.:
  ```json
  {"result": {"tool_used": "create_user", "arguments": {"name": "chandan", "email": "chandan@x.com", "phone": "9876543210"}, "output": {"id": 12, "name": "chandan", ...}}}
  ```

## Notes on "low cost"
- 0.5B model runs fine on a single T4 and even on CPU for light traffic; swap
  `BASE_MODEL`/`DEFAULT_MODEL_NAME` for any other causal LM on the Hub.
- QLoRA (4-bit base + LoRA adapters) keeps fine-tuning cheap and the adapter
  itself is a few MB, so re-training/redeploying is fast.
- All DB writes go through parameterized SQLAlchemy `select`/`update` -- the
  LLM only decides *which* action/fields to use, never generates raw SQL.
