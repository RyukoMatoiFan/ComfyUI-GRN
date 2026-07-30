"""No-op sequence-parallel interface for ComfyUI's single-process runtime."""

from __future__ import annotations


class SequenceParallelManager:
    @staticmethod
    def sp_on():
        return False

    @staticmethod
    def get_sp_size():
        return 1


def sp_split_sequence_by_dim(sequence, seqlen_dim=1):
    return sequence


def sp_gather_sequence_by_dim(sequence, seqlen_dim=1):
    return sequence


def sp_all_to_all(sequence, scatter_dim, gather_dim):
    return sequence
