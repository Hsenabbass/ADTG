"""CERT schema, source-clock constants, and artifact digests."""

import hashlib

import numpy as np


SOURCES = ("file", "logon", "device")
ACTIONS = (
    ("file", "File Open"), ("file", "File Write"), ("logon", "Logon"),
    ("logon", "Logoff"), ("device", "Connect"), ("device", "Disconnect"),
)
SCOPES = ("user_key", "host_key", "pair_key")
DATE_FORMAT = "%m/%d/%Y %H:%M:%S"
DAY = 86_400
HOUR = 3_600


def digest(*arrays):
    sha = hashlib.sha256()
    for array in arrays:
        a = np.ascontiguousarray(array)
        sha.update(str(a.shape).encode())
        sha.update(str(a.dtype).encode())
        sha.update(a.tobytes())
    return sha.hexdigest()


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
