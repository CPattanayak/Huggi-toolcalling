"""
Modal deployment:

    modal deploy modal_app.py

Exposes:
    POST /create   {"name":..,"address":..,"email":..,"phone":..}
    GET  /search?name=..&phone=..   (any combination of name/address/email/phone/id)
    PUT  /update   {"lookup": {...any combo...}, "data": {...any combo...}}
    POST /agent    {"prompt": "natural language instruction"} -> LangGraph tool-calling agent

The agent's model is the base HF model + the QLoRA adapter persisted on
`qlora-adapter-vol` by finetune/qlora_train.py (loaded once per container in
@modal.enter, then reused -- no re-fine-tuning at request time).
"""
import os
import modal
from pydantic import BaseModel

from agent.graph import build_graph

app = modal.App("user-agentic-system")

VOLUME_NAME = "qlora-adapter-vol"
VOLUME_PATH = "/vol/adapter"
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

# Create a Postgres connection string secret beforehand:
#   modal secret create postgres-secret DATABASE_URL=postgresql://user:pass@host:5432/dbname
db_secret = modal.Secret.from_name("postgres-secret")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch", "transformers", "accelerate", "bitsandbytes", "peft",
        "langgraph", "langchain-core",
        "sqlalchemy", "psycopg2-binary", "fastapi[standard]",
    )
    .add_local_python_source("agent", "db")  # ship our local packages into the image
)


def _serialize(u):
    return {"id": u.id, "name": u.name, "address": u.address, "email": u.email, "phone": u.phone}


@app.cls(image=image, volumes={VOLUME_PATH: volume}, secrets=[db_secret], gpu="T4", scaledown_window=300)
class AgentService:

    @modal.enter()
    def load(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
        from db.session import init_engine

        init_engine(os.environ["DATABASE_URL"])

        adapter_path = f"{VOLUME_PATH}/qlora-adapter"
        if os.path.exists(adapter_path):
            base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype="auto", device_map="auto")
            self.model = PeftModel.from_pretrained(base_model, adapter_path)
            self.tokenizer = AutoTokenizer.from_pretrained(adapter_path)
            print(f"Loaded QLoRA adapter + tokenizer from {adapter_path}")
        else:
            self.model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype="auto", device_map="auto")
            self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
            print("No adapter found on volume yet; using base model + tokenizer.")

        self.compiled_graph = build_graph(model=self.model, tokenizer=self.tokenizer)

    @modal.method()
    def run(self, prompt: str):
        return self.compiled_graph.run(prompt)


agent_service = AgentService()


# --- Pydantic schemas for the /agent endpoint (gives clean auto-docs) ---
class AgentRequest(BaseModel):
    prompt: str


class AgentResponse(BaseModel):
    result: dict


@app.function(image=image, secrets=[db_secret])
@modal.fastapi_endpoint(method="POST", docs=True)
def create(payload: dict):
    from db.session import get_session, init_engine
    from db import crud
    init_engine(os.environ["DATABASE_URL"])
    db = get_session()
    try:
        user = crud.create_user(db, **{k: payload.get(k) for k in ("name", "address", "email", "phone")})
        return _serialize(user)
    except ValueError as e:
        return {"error": str(e)}
    finally:
        db.close()


@app.function(image=image, secrets=[db_secret])
@modal.fastapi_endpoint(method="GET", docs=True)
def search(name: str = None, address: str = None, email: str = None, phone: str = None, id: int = None):
    from db.session import get_session, init_engine
    from db import crud
    init_engine(os.environ["DATABASE_URL"])
    db = get_session()
    try:
        filters = {k: v for k, v in dict(name=name, address=address, email=email, phone=phone, id=id).items() if v is not None}
        users = crud.search_users(db, **filters)
        return [_serialize(u) for u in users]
    finally:
        db.close()


@app.function(image=image, secrets=[db_secret])
@modal.fastapi_endpoint(method="PUT", docs=True)
def update(payload: dict):
    """payload = {"lookup": {...any combo...}, "data": {...any combo...}}"""
    from db.session import get_session, init_engine
    from db import crud
    init_engine(os.environ["DATABASE_URL"])
    db = get_session()
    try:
        count = crud.update_user(db, payload.get("lookup", {}), payload.get("data", {}))
        return {"updated_rows": count}
    except ValueError as e:
        return {"error": str(e)}
    finally:
        db.close()


@app.function(image=image, secrets=[db_secret])
@modal.fastapi_endpoint(method="POST", docs=True)
def agent(payload: AgentRequest) -> AgentResponse:
    """
    Natural language endpoint.
    Example payloads:
      {"prompt": "add user chandan, email chandan@x.com, phone 9876543210"}
      {"prompt": "update user with email chandan@x.com, set phone to 999..."}
      {"prompt": "search by name chandan and phone 987"}
    """
    result = agent_service.run.remote(payload.prompt)
    return AgentResponse(result=result)
