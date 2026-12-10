"""SQLAlchemy declarative base, in its own module so Alembic's ``env.py`` can
import it through the package system instead of importlib hacks.
"""

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Base class for all database models."""
