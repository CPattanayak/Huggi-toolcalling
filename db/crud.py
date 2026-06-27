"""
Dynamic query layer.

search_users(**filters) and update_user(lookup, updates) both accept ANY
subset/permutation of {id, name, address, email, phone}. Only the keys that
are actually passed (non-None) are turned into WHERE clauses, so callers can
mix and match freely:

    search_users(db, name="John")
    search_users(db, name="John", phone="98")
    search_users(db, email="x@y.com", address="Pune")
    update_user(db, lookup={"email": "x@y.com"}, updates={"phone": "999", "address": "..."})
"""
from typing import Optional
from sqlalchemy import select, update as sa_update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from .models import User

SEARCHABLE_FIELDS = ["id", "name", "address", "email", "phone"]
WRITABLE_FIELDS = ["name", "address", "email", "phone"]


def create_user(db: Session, name: str = None, address: str = None,
                 email: str = None, phone: str = None) -> User:
    user = User(name=name, address=address, email=email, phone=phone)
    db.add(user)
    try:
        db.commit()
    except IntegrityError as e:
        db.rollback()
        if email is not None:
            raise ValueError(f"A user with email '{email}' already exists.") from e
        raise ValueError("Could not create user: a uniqueness constraint was violated.") from e
    db.refresh(user)
    return user


def _build_clauses(filters: dict):
    clauses = []
    for field, value in filters.items():
        if value is None or field not in SEARCHABLE_FIELDS:
            continue
        col = getattr(User, field)
        if field == "id":
            clauses.append(col == value)
        else:
            # case-insensitive partial match for text fields
            clauses.append(col.ilike(f"%{value}%"))
    return clauses


def search_users(db: Session, **filters) -> list:
    """Any combination of id/name/address/email/phone. No filters => all rows."""
    stmt = select(User)
    for clause in _build_clauses(filters):
        stmt = stmt.where(clause)
    return db.execute(stmt).scalars().all()


def update_user(db: Session, lookup: dict, updates: dict) -> int:
    """
    lookup: dict subset of SEARCHABLE_FIELDS identifying target row(s).
    updates: dict subset of WRITABLE_FIELDS to set.
    Returns number of rows updated.
    """
    clauses = _build_clauses(lookup)
    if not clauses:
        raise ValueError("At least one lookup field is required to update.")

    valid_updates = {k: v for k, v in updates.items() if k in WRITABLE_FIELDS and v is not None}
    if not valid_updates:
        raise ValueError("No valid update fields provided.")

    stmt = sa_update(User)
    for clause in clauses:
        stmt = stmt.where(clause)
    stmt = stmt.values(**valid_updates)

    result = db.execute(stmt)
    db.commit()
    return result.rowcount


def delete_user(db: Session, lookup: dict) -> int:
    clauses = _build_clauses(lookup)
    if not clauses:
        raise ValueError("At least one lookup field is required to delete.")
    stmt = select(User)
    for clause in clauses:
        stmt = stmt.where(clause)
    rows = db.execute(stmt).scalars().all()
    count = len(rows)
    for r in rows:
        db.delete(r)
    db.commit()
    return count
