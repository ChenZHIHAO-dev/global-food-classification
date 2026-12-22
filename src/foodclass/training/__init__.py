"""Fold-local classical heads and nested cross-validation."""
from .heads import fit_head, make_head
from .validation import cross_validate

__all__ = ["fit_head", "make_head", "cross_validate"]
