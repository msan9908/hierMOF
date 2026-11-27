"""Parameter/checkpoint formats shared with historical MOFMOD runs."""

import pickle

from flax import serialization


def save_model(params, path):
    with open(path, "wb") as handle:
        handle.write(serialization.to_bytes(params))


def load_model(params, path):
    with open(path, "rb") as handle:
        return serialization.from_bytes(params, handle.read())


def save_checkpoint(params, opt_state, path):
    with open(path, "wb") as handle:
        pickle.dump({"params": params, "opt_state": opt_state}, handle)


def load_checkpoint(path):
    with open(path, "rb") as handle:
        checkpoint = pickle.load(handle)
    return checkpoint["params"], checkpoint["opt_state"]
