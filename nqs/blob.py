# Sync a run directory with an Azure blob container through a SAS URL. No SDK needed on the node.
# BLOB_SAS = https://ACCOUNT.blob.core.windows.net/CONTAINER?sv=..., BLOB_PREFIX = runs/NAME.
# Without BLOB_SAS both functions do nothing, so the same scripts run on a laptop.
import os, re, urllib.request, urllib.error
from pathlib import Path

SAS, PREFIX = os.environ.get("BLOB_SAS"), os.environ.get("BLOB_PREFIX", "")


def _url(name, extra=""):
    base, q = SAS.split("?", 1)
    return f"{base}/{PREFIX}/{name}?{q}{extra}" if name is not None else f"{base}?{q}{extra}"


def push(folder, names=None):
    if not SAS:
        return
    for p in Path(folder).iterdir():
        if p.is_file() and (names is None or p.name in names):
            try:
                req = urllib.request.Request(_url(p.name), data=p.read_bytes(), method="PUT",
                                             headers={"x-ms-blob-type": "BlockBlob"})
                urllib.request.urlopen(req, timeout=120).read()
            except Exception as err:                 # never kill a run for a failed upload
                print(f"blob push {p.name}: {err}", flush=True)


def pull(folder):
    if not SAS:
        return
    try:
        xml = urllib.request.urlopen(_url(None, f"&restype=container&comp=list&prefix={PREFIX}/"),
                                     timeout=60).read().decode()
    except Exception as err:
        print(f"blob list: {err}", flush=True)
        return
    for name in re.findall(r"<Name>(.*?)</Name>", xml):
        rel = name[len(PREFIX) + 1:]
        if "/" in rel or not rel:
            continue
        try:
            (Path(folder) / rel).write_bytes(urllib.request.urlopen(_url(rel), timeout=120).read())
        except Exception as err:
            print(f"blob pull {rel}: {err}", flush=True)
