import torch


def load_dictionary(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def load_sequence(path):
    return torch.load(path, map_location="cpu", weights_only=True)
