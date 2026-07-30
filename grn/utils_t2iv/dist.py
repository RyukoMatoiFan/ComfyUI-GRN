"""Minimal single-process compatibility layer for the upstream GRN model."""

from __future__ import annotations

import functools
import torch


def get_device():
    return torch.device("cpu")


def is_visualizer():
    return True


def for_visualize(function):
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        return function(*args, **kwargs)

    return wrapper
