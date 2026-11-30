"""Alias entry point so both `uvicorn main:app` and `uvicorn app:app` work identically."""
from main import app

__all__ = ["app"]
