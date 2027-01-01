"""Original targets and splits for the two benchmark problems."""
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

HOME = Path(__file__).resolve().parent
RESULTS = HOME / "results"
BASE = "https://archive.ics.uci.edu/static/public/"
URLS = {"digits": "80/optical+recognition+of+handwritten+digits.zip",
        "abalone": "1/abalone.zip"}
HASHES = {
    "optdigits.tra": "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd",
    "optdigits.tes": "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8",
    "abalone.data": "de37cdcdcaaa50c309d514f248f7c2302a5f1f88c168905eba23fe2fbc78449f",
}


def data_file(task, member):
    path = HOME / "data" / URLS[task].rsplit("/", 1)[-1]
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        with urlopen(BASE + URLS[task], timeout=60) as stream:
            path.write_bytes(stream.read())
    with ZipFile(path) as z:
        raw = z.read(member)
    if hashlib.sha256(raw).hexdigest() != HASHES[member]:
        raise ValueError(f"Unexpected data for {member}")
    return io.BytesIO(raw)


def load_data(task):
    if task == "digits":
        train, test = (np.loadtxt(data_file(task, "optdigits." + s), delimiter=",")
                       for s in ("tra", "tes"))
        mean, sd = train[:, :-1].mean(), train[:, :-1].std()
        return [((a[:, :-1] - mean) / sd, a[:, -1].astype(np.int64))
                for a in (train, test)], 1.
    if task != "abalone":
        raise ValueError(task)
    a = np.loadtxt(data_file(task, "abalone.data"), dtype=str, delimiter=",")
    x = np.column_stack((a[:, :1] == ["M", "F", "I"], a[:, 1:-1].astype(float)))
    y = a[:, -1].astype(float)
    idx = np.random.default_rng(813).permutation(len(a))
    tr, te = np.split(idx, [int(.80 * len(y))])
    x = (x - x[tr].mean(0)) / x[tr].std(0)
    sd = y[tr].std()
    y = (y - y[tr].mean()) / sd
    return [(x[tr], y[tr]), (x[te], y[te])], sd
