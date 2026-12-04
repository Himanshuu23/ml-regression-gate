import os


def has(name):
    return name in os.environ.get("MLGATE_INJECT", "").split(",")


def active():
    return os.environ.get("MLGATE_INJECT", "")
