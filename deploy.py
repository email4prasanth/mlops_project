import argparse
import json
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen
from uuid import uuid4

from gate import BASE, VERSIONS, live_model
from local_inference import ROOT

NAME = "txn-risk-scorer"


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True).strip()


def wait_ready(expected):
    deadline = time.monotonic() + 45
    last = "no response"
    while time.monotonic() < deadline:
        try:
            with urlopen(BASE + "/healthz", timeout=2) as response:
                if response.status != 200:
                    raise RuntimeError("Health check failed")
            actual = live_model()
            if all(actual.get(k) == expected[k]
                   for k in ("model_name", "model_version", "sha256")):
                return
            last = str(actual)
        except (URLError, OSError, ValueError) as error:
            last = str(error)
        time.sleep(1)
    raise RuntimeError(f"Readiness timeout. Last result: {last}")


def validate():
    subprocess.run(
        [sys.executable, str(ROOT / "tools/validate_endpoint.py"),
         "--base-url", BASE],
        check=True, timeout=180,
    )


def deploy(version, simulate_failure=False):
    previous = live_model()
    gate = subprocess.run([sys.executable, str(ROOT / "gate.py"), version])
    if gate.returncode:
        print("No switch. Live:", live_model()["model_version"])
        return 1

    old = json.loads(docker("container", "inspect", NAME))[0]
    old_id = old["Id"]
    bindings = old["NetworkSettings"]["Ports"].get("8080/tcp") or []
    if not old["State"]["Running"] or not any(
        p["HostPort"] == "8080" and p["HostIp"] == "127.0.0.1" for p in bindings
    ):
        raise RuntimeError("Expected txn-risk-scorer on 127.0.0.1:8080")

    folder = ROOT / "models" / version
    card = json.loads((folder / "model_card.json").read_text(encoding="utf-8"))
    expected = {
        "model_name": card["model_name"],
        "model_version": version,
        "sha256": card["artifact"]["sha256"],
    }
    if live_model() != previous:
        raise RuntimeError("Live identity changed during evaluation. Retry.")

    # Prepare the new container before interrupting the existing service.
    token = uuid4().hex[:10]
    backup = f"{NAME}-previous-{token}"
    candidate = docker(
        "create", "--name", f"{NAME}-candidate-{token}",
        "--restart", "unless-stopped", "-p", "127.0.0.1:8080:8080",
        "--mount", f"type=bind,source={folder},target=/models/current,readonly",
        "-e", "MODEL_DIR=/models/current", old["Image"],
    )
    try:
        print(f"Switching {previous['model_version']} -> {version}", flush=True)
        docker("stop", old_id)
        docker("start", candidate)
        wait_ready(expected)
        validate()
        if simulate_failure:
            raise RuntimeError("Simulated failure after validation")
        docker("rename", old_id, backup)
        docker("rename", candidate, NAME)
    except (Exception, KeyboardInterrupt) as error:
        print("Switch failed. Restoring original container:", error, flush=True)
        try:
            docker("rm", "-f", candidate)
            original = json.loads(docker("container", "inspect", old_id))[0]
            if original["Name"] != "/" + NAME:
                docker("rename", old_id, NAME)
            if not original["State"]["Running"]:
                docker("start", old_id)
            wait_ready(previous)
            validate()
        except (Exception, KeyboardInterrupt) as recovery_error:
            print("ROLLBACK UNVERIFIED:", recovery_error, file=sys.stderr)
            print("Original ID:", old_id, "Candidate ID:", candidate, file=sys.stderr)
            return 2
        print("ROLLBACK verified. Live:", previous["model_version"])
        return 1

    print("DEPLOYED:", version, "Stopped backup:", backup)
    return 0


def main():
    parser = argparse.ArgumentParser(description="Gate and deploy a local model version.")
    parser.add_argument("version", choices=VERSIONS)
    parser.add_argument("--simulate-failure", action="store_true",
                        help="Exercise rollback after candidate validation")
    args = parser.parse_args()
    try:
        return deploy(args.version, args.simulate_failure)
    except Exception as error:
        print("Deployment aborted:", error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
