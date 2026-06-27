"""
LangChain @tool definitions wrapping the dynamic SQLAlchemy CRUD layer.

These are the only things the LLM is ever allowed to call -- it picks a tool
name + arguments, the tool itself does parameterized SQL, never raw SQL from
the model.
"""
from typing import Optional
from langchain_core.tools import tool

from db.session import get_session
from db import crud


def _serialize(u) -> dict:
    return {"id": u.id, "name": u.name, "address": u.address, "email": u.email, "phone": u.phone}


@tool
def create_user(name: Optional[str] = None, address: Optional[str] = None,
                 email: Optional[str] = None, phone: Optional[str] = None) -> dict:
    """Create a new user record. Use when the prompt asks to add/create/register/insert a user.
    Provide whichever of name, address, email, phone are mentioned."""
    db = get_session()
    try:
        user = crud.create_user(db, name=name, address=address, email=email, phone=phone)
        return _serialize(user)
    except ValueError as e:
        return {"error": str(e)}
    finally:
        db.close()


@tool
def search_user(id: Optional[int] = None, name: Optional[str] = None, address: Optional[str] = None,
                 email: Optional[str] = None, phone: Optional[str] = None) -> list:
    """Search/find/look up/show users. Use when the prompt asks to search/find/get/look up/list users.
    Provide any combination of id, name, address, email, phone that the prompt mentions as the filter."""
    db = get_session()
    try:
        filters = {k: v for k, v in dict(id=id, name=name, address=address, email=email, phone=phone).items()
                   if v is not None}
        users = crud.search_users(db, **filters)
        return [_serialize(u) for u in users]
    finally:
        db.close()


@tool
def update_user(lookup_id: Optional[int] = None, lookup_name: Optional[str] = None,
                 lookup_address: Optional[str] = None, lookup_email: Optional[str] = None,
                 lookup_phone: Optional[str] = None, new_name: Optional[str] = None,
                 new_address: Optional[str] = None, new_email: Optional[str] = None,
                 new_phone: Optional[str] = None) -> dict:
    """Update/change/modify/edit a user. Use when the prompt asks to update/change/modify a user's field(s).
    The lookup_* args identify which existing user(s) to target (any combination).
    The new_* args are the field values to change to (any combination)."""
    db = get_session()
    try:
        lookup = {k: v for k, v in dict(id=lookup_id, name=lookup_name, address=lookup_address,
                                          email=lookup_email, phone=lookup_phone).items() if v is not None}
        data = {k: v for k, v in dict(name=new_name, address=new_address, email=new_email,
                                        phone=new_phone).items() if v is not None}
        count = crud.update_user(db, lookup, data)
        return {"updated_rows": count}
    finally:
        db.close()


TOOLS = [create_user, search_user, update_user]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}
