"""
QLoRA + TRL SFTTrainer fine-tuning for the tool-calling router model, run as
a Modal function.

    modal run finetune/qlora_train.py

Why SFTTrainer over a raw Trainer here:
  - handles prompt/response formatting + masking and (optionally) sequence
    packing for us, so more of every batch is useful signal -> fewer steps,
    less wall-clock GPU time for the same quality.
  - works natively with PEFT (`peft_config=...`), so QLoRA setup is a single
    argument instead of manual prepare_model_for_kbit_training plumbing.

Why a bigger dataset:
  - Qwen2.5-0.5B is small and has much less "spare capacity" to infer correct
    tool selection from a handful of examples than a 7B+ model would. A small
    base model generalizes from breadth/coverage, not from extra epochs over
    a few rows, so we programmatically expand a template grid into hundreds
    of varied (prompt -> tool_call) pairs covering every field permutation
    across create_user / search_user / update_user.

Training format matches LangGraph's ToolNode / agent/graph.py exactly: each
example is a chat (system + user + assistant) where the assistant message is
a native tool_call (using the tokenizer's chat template + `tools=`), not a
hand-rolled JSON blob. This is the same format `ChatHuggingFace.bind_tools`
expects at inference time, so what's learned here is directly what gets used.

Saves the LoRA adapter into a Modal Volume so the serving app (modal_app.py)
loads base_model + adapter at container start instead of re-training.
"""
import itertools
import random

import modal

app = modal.App("user-agentic-qlora-train")

VOLUME_NAME = "qlora-adapter-vol"
VOLUME_PATH = "/vol/adapter"
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch", "transformers", "accelerate", "bitsandbytes", "peft", "datasets", "trl"
)

SYSTEM_PROMPT = """You are a tool-calling assistant for a user-record system.
You MUST respond by calling exactly one of the available tools:
- create_user: prompt says add/create/register/insert a user.
- search_user: prompt says search/find/look up/show/get/list users.
- update_user: prompt says update/change/modify/edit a user's field(s)
  (lookup_* args identify the existing record, new_* args are the values to change to).
Only pass argument values explicitly present in the prompt; never invent values.
"""

# Tool schemas mirroring agent/tools.py exactly (kept inline so this training
# script has no import-time dependency on the serving package).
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
            "description": "Search/find users by any combination of fields.",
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
            "description": "Update an existing user's field(s).",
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

# ---------------------------------------------------------------------------
# Synthetic dataset generation: a small model needs breadth, so we enumerate
# every field permutation/combination instead of writing examples by hand.
# ---------------------------------------------------------------------------
NAMES = ["John Smith", "Asha Rao", "Priya Nair", "David Lee", "Maria Garcia", "Wei Chen", "Fatima Khan", "Chandan"]
# NOTE: no internal commas here. _kv_phrase() below joins multiple fields with
# ", " -- if an address value also contained a comma (e.g. "12 MG Road,
# Bengaluru"), a prompt like "name John Smith, address 12 MG Road, Bengaluru,
# email john@x.com" becomes ambiguous about which commas are field separators
# vs. part of the address itself, and a small model learns to extract it
# inconsistently (sometimes truncating/dropping the address). Keep these
# comma-free.
ADDRESSES = ["12 MG Road Bengaluru", "5 Park Street Kolkata", "221B Baker Street", "44 Elm Avenue Austin"]
EMAILS = ["john@x.com", "asha@example.com", "priya.n@mail.com", "d.lee@corp.com", "chandan@x.com"]
PHONES = ["9000000001", "9876543210", "9222222222", "9111111111"]

FIELD_POOLS = {"name": NAMES, "address": ADDRESSES, "email": EMAILS, "phone": PHONES}
ALL_FIELDS = ["name", "address", "email", "phone"]
FIELD_LABELS = {"name": "name", "address": "address", "email": "email", "phone": "phone number"}

CREATE_TEMPLATES = [
    "Add a new user {kv}",
    "Create a user record with {kv}",
    "Register a new user: {kv}",
    "Please insert a user with {kv}",
]
SEARCH_TEMPLATES = [
    "Find users with {kv}",
    "Search for a user where {kv}",
    "Look up the user matching {kv}",
    "Show me users having {kv}",
    "Search by {kv}",
]
UPDATE_TEMPLATES = [
    "Update {set_kv} for the user with {lookup_kv}",
    "Change {set_kv} for user identified by {lookup_kv}",
    "For the user with {lookup_kv}, set {set_kv}",
]


def _kv_phrase(fields_with_values: dict) -> str:
    parts = [f"{FIELD_LABELS[f]} {v}" for f, v in fields_with_values.items()]
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def build_dataset(seed: int = 42):
    """Yields dicts: {"prompt": str, "tool": str, "arguments": dict}."""
    rng = random.Random(seed)
    examples = []

    # create_user: every non-empty subset of fields, multiple phrasings.
    for r in range(1, len(ALL_FIELDS) + 1):
        for combo in itertools.combinations(ALL_FIELDS, r):
            values = {f: rng.choice(FIELD_POOLS[f]) for f in combo}
            instruction = rng.choice(CREATE_TEMPLATES).format(kv=_kv_phrase(values))
            examples.append({"prompt": instruction, "tool": "create_user", "arguments": values})

    # search_user: every non-empty subset of fields as filters.
    for r in range(1, len(ALL_FIELDS) + 1):
        for combo in itertools.combinations(ALL_FIELDS, r):
            values = {f: rng.choice(FIELD_POOLS[f]) for f in combo}
            instruction = rng.choice(SEARCH_TEMPLATES).format(kv=_kv_phrase(values))
            examples.append({"prompt": instruction, "tool": "search_user", "arguments": values})

    # update_user: lookup is 1-2 fields, data (the change) is 1-2 *different* fields,
    # mapped onto the tool's lookup_*/new_* argument names.
    for lookup_r in (1, 2):
        for lookup_combo in itertools.combinations(ALL_FIELDS, lookup_r):
            remaining = [f for f in ALL_FIELDS if f not in lookup_combo]
            if not remaining:
                continue
            for data_r in range(1, len(remaining) + 1):
                for data_combo in itertools.combinations(remaining, data_r):
                    lookup_values = {f: rng.choice(FIELD_POOLS[f]) for f in lookup_combo}
                    data_values = {f: rng.choice(FIELD_POOLS[f]) for f in data_combo}
                    instruction = rng.choice(UPDATE_TEMPLATES).format(
                        set_kv=_kv_phrase(data_values), lookup_kv=_kv_phrase(lookup_values)
                    )
                    arguments = {f"lookup_{k}": v for k, v in lookup_values.items()}
                    arguments.update({f"new_{k}": v for k, v in data_values.items()})
                    examples.append({"prompt": instruction, "tool": "update_user", "arguments": arguments})

    rng.shuffle(examples)
    return examples


@app.function(image=image, gpu="L4", volumes={VOLUME_PATH: volume}, timeout=3600)
def train():
    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig
    from trl import SFTTrainer, SFTConfig

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 4-bit NF4 quantized base model -> small VRAM footprint, lets a single
    # cheap L4/T4-class GPU fine-tune comfortably even with bigger batches.
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, quantization_config=bnb_config, device_map="auto"
    )

    lora_config = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    raw_examples = build_dataset()
    print(f"Training on {len(raw_examples)} synthetic tool-call examples")

    def to_chat_text(ex):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": ex["prompt"]},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        # IMPORTANT: keep `arguments` as a dict here. The chat
                        # template itself JSON-serializes it -- pre-encoding
                        # it with json.dumps() double-encodes the value
                        # (you'd get "arguments": "{\"name\": \"John\"}"
                        # instead of "arguments": {"name": "John"}), which
                        # trains the model on a malformed target it then
                        # faithfully reproduces, and which downstream parsing
                        # (and the bind_tools/ToolNode path) won't match.
                        "function": {"name": ex["tool"], "arguments": ex["arguments"]},
                    }
                ],
            },
        ]
        text = tokenizer.apply_chat_template(
            messages, tools=TOOL_SCHEMAS, tokenize=False, add_generation_prompt=False,
        )
        return {"text": text}

    ds = Dataset.from_list([to_chat_text(e) for e in raw_examples])

    # Sanity check: print one rendered example before committing GPU time to
    # training. If "arguments" here is a string instead of a JSON object,
    # something upstream is double-encoding -- stop and fix before training.
    print("=== Sample training example ===")
    print(ds[0]["text"])
    print("================================")

    split = ds.train_test_split(test_size=0.1, seed=42)

    sft_config = SFTConfig(
        output_dir="/tmp/qlora_out",
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        num_train_epochs=3,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="no",
        bf16=True,
        packing=True,            # pack multiple short examples per sequence -> fewer steps
        max_length=512,           # tool schemas + chat template add overhead vs. plain JSON
                                  # (renamed from max_seq_length in newer trl versions)
        report_to=[],
        dataset_text_field="text",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=split["train"],
        eval_dataset=split["test"],
        peft_config=lora_config,   # SFTTrainer wraps the model with PEFT for us
    )
    trainer.train()

    adapter_path = f"{VOLUME_PATH}/qlora-adapter"
    trainer.model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    volume.commit()  # persist to the Modal Volume
    print(f"Adapter saved to volume at {adapter_path}")


@app.local_entrypoint()
def main():
    train.remote()
