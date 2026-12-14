# Azure ML jobs over plain REST: submit a job, read its status and logs, list and fetch blobs.
# No SDK and no CLI, so it runs anywhere Python and a service principal are available.
#
# Environment:
#   AZURE_TENANT_ID, AZURE_CLIENT_ID, AZURE_CLIENT_SECRET, AZURE_SUBSCRIPTION_ID   the service principal
#   QMBL_STORAGE      storage account that holds the code, the control files and the runs (required)
#   QMBL_RG           resource group (default "qmbl")
#   QMBL_WORKSPACE    Azure ML workspace (default "qmbl-ws")
#
# From the shell: python azjob.py "status('batch1')"
import datetime, io, json, os, sys, tarfile

import requests
from azure.identity import ClientSecretCredential
from azure.storage.blob import BlobServiceClient, ContainerSasPermissions, generate_container_sas

cred = ClientSecretCredential(os.environ["AZURE_TENANT_ID"], os.environ["AZURE_CLIENT_ID"],
                              os.environ["AZURE_CLIENT_SECRET"])
SUB = os.environ["AZURE_SUBSCRIPTION_ID"]
RG = os.environ.get("QMBL_RG", "qmbl")
SA = os.environ["QMBL_STORAGE"]
M = "https://management.azure.com"
RGP = f"/subscriptions/{SUB}/resourceGroups/{RG}/providers"
W = f"{RGP}/Microsoft.MachineLearningServices/workspaces/{os.environ.get('QMBL_WORKSPACE', 'qmbl-ws')}"
V = "2024-04-01"
CONTAINER = "qmbl"
_key = None


def H():
    token = cred.get_token("https://management.azure.com/.default").token
    return {"Authorization": "Bearer " + token, "Content-Type": "application/json"}


def key():
    global _key
    if _key is None:
        url = f"{M}{RGP}/Microsoft.Storage/storageAccounts/{SA}/listKeys?api-version=2023-01-01"
        _key = requests.post(url, headers=H()).json()["keys"][0]["value"]
    return _key


def svc():
    return BlobServiceClient(f"https://{SA}.blob.core.windows.net", credential=key())


def sas(container=CONTAINER, hours=72):
    """A read/write URL for the container. The job gets it as BLOB_SAS and needs no other credential."""
    perm = ContainerSasPermissions(read=True, write=True, list=True, create=True, add=True)
    t = generate_container_sas(SA, container, account_key=key(), permission=perm,
                               expiry=datetime.datetime.utcnow() + datetime.timedelta(hours=hours))
    return f"https://{SA}.blob.core.windows.net/{container}?{t}"


def upload_code(folder, name="code.tgz"):
    """Pack a folder (the files of nqs/) and store it as code/NAME. A job downloads and unpacks it."""
    c = svc().get_container_client(CONTAINER)
    try:
        c.create_container()
    except Exception:
        pass
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for f in sorted(os.listdir(folder)):
            if f.startswith("__") or f == "runs":
                continue
            t.add(os.path.join(folder, f), arcname=f)
    c.upload_blob("code/" + name, buf.getvalue(), overwrite=True)
    return len(buf.getvalue())


def ensure_env():
    body = {"properties": {"image": "mcr.microsoft.com/devcontainers/python:3.13", "osType": "Linux"}}
    r = requests.put(f"{M}{W}/environments/qmblpy/versions/1?api-version={V}", headers=H(), data=json.dumps(body))
    return r.status_code, r.text[:200]


def submit(name, script, compute="a100lp", code="code.tgz", env=None):
    """Start a command job. It unpacks the code, runs setup.sh, then runs SCRIPT. Timeout 8 hours."""
    s = sas()
    base, q = s.split("?", 1)
    ev = {"BLOB_SAS": s, "BLOB_PREFIX": f"runs/{name}", "CODE_URL": f"{base}/code/{code}?{q}", "RUN_NAME": name,
          "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}       # several runs share one GPU
    ev.update(env or {})
    cmd = ('set -e; mkdir -p work && cd work && curl -sS "$CODE_URL" -o code.tgz && tar xzf code.tgz '
           "&& bash setup.sh && " + script)
    body = {"properties": {"jobType": "Command", "displayName": name, "experimentName": "qmbl", "command": cmd,
                           "environmentId": f"{W}/environments/qmblpy/versions/1",
                           "computeId": f"{W}/computes/{compute}", "environmentVariables": ev,
                           "resources": {"instanceCount": 1},
                           "limits": {"jobLimitsType": "Command", "timeout": "PT8H"}}}
    r = requests.put(f"{M}{W}/jobs/{name}?api-version={V}", headers=H(), data=json.dumps(body))
    return r.status_code, r.text[:300] if r.status_code >= 300 else "ok"


def status(name):
    j = requests.get(f"{M}{W}/jobs/{name}?api-version={V}", headers=H()).json()
    return j.get("properties", {}).get("status"), j.get("error")


def cancel(name):
    return requests.post(f"{M}{W}/jobs/{name}/cancel?api-version={V}", headers=H()).status_code


def ls(prefix, container=CONTAINER):
    return [(b.name, b.size) for b in svc().get_container_client(container).list_blobs(name_starts_with=prefix)]


def get(name, container=CONTAINER):
    return svc().get_container_client(container).download_blob(name).readall()


def log(name, tail=30):
    """Last lines of the job's output. A restarted job writes one file per attempt, and the files are joined
    in name order, so after an eviction the lines are not strictly in time order."""
    c = svc()
    found = []
    for cn in [x.name for x in c.list_containers()]:
        try:
            for b in c.get_container_client(cn).list_blobs(name_starts_with=f"ExperimentRun/dcid.{name}/user_logs/"):
                found.append((cn, b.name))
        except Exception:
            pass
    txt = ""
    for cn, b in found:
        txt += c.get_container_client(cn).download_blob(b).readall().decode(errors="replace")
    return "\n".join(txt.splitlines()[-tail:])


def nodes(compute="a100lp"):
    j = requests.get(f"{M}{W}/computes/{compute}?api-version={V}", headers=H()).json()["properties"]["properties"]
    return j.get("currentNodeCount"), j.get("nodeStateCounts"), j.get("allocationState"), j.get("errors")


def cost():
    """Month-to-date cost of the resource group. Azure reports it hours late, so the agent also counts
    node-hours itself."""
    q = f"{M}/subscriptions/{SUB}/resourceGroups/{RG}/providers/Microsoft.CostManagement/query?api-version=2023-03-01"
    body = {"type": "ActualCost", "timeframe": "MonthToDate",
            "dataset": {"granularity": "None", "aggregation": {"c": {"name": "Cost", "function": "Sum"}}}}
    return requests.post(q, headers=H(), data=json.dumps(body)).json().get("properties", {}).get("rows")


if __name__ == "__main__":
    print(eval(sys.argv[1]))
