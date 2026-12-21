"""
Unattended VESSL smoke test for Option A (approved by Juli 2026-12-13: take the next free A100 without asking).

  1. Poll every 2 min until A100 x1 has capacity, then create workspace "sycophancy" (storage at /root).
  2. Wait until it is running, read its SSH endpoint, write a "Host vessl-grpo" block in ~/.ssh/config.
  3. Sync code + .env, run vessl/setup.sh.
  4. Smoke checks (2026-12-14 plan; the 2026-12-13 plan's logs are in vessl/smoke_logs/):
       a) smoke_nano54: R-Nano reward with gpt-5.4-nano-2026-03-17 (pre-registration D8), SFT init, 6 steps
       b) evaluation generation (Amendment E1), 24 prompts each: SFT on the eval set, and the GRPO path on the
          paired rewrites using the adapter that (a) just saved
  5. Copy logs to vessl/smoke_logs/2026-12-14/, then ALWAYS pause the workspace (also on any error, at a 2.5 h cap).

Run on the Mac:  /opt/homebrew/Caskroom/miniconda/base/bin/python vessl/auto_smoke.py
Log: vessl/auto_smoke.log
"""

import json
import os
import re
import subprocess
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LOG = os.path.join(REPO, "vessl", "auto_smoke.log")
OUT = os.path.join(REPO, "vessl", "smoke_logs", "2026-12-14")
VESSL = os.path.expanduser("~/.local/bin/vesslctl")
HOST = "vessl-grpo"
KEY = os.path.expanduser("~/.ssh/id_ed25519")
NAME = "sycophancy"
SPEC = "resourcespec-a100x1"
CREATE = [VESSL, "workspace", "create", "--name", NAME, "--cluster", "cluster-betelgeuse", "--resource-spec", SPEC,
          "--image", "quay.io/vessl-ai/torch:2.9.1-cuda13.0.1-py3.13-slim", "--ssh-key", "sshkey-4x4axne1tyon",
          "--cluster-volume", "clustervol-t8fmgopzdtix:/root"]
GPU_CAP_S = 2.5 * 3600
ADAPTER = "technojules/qwen3.5-2b-sft-medquad"
SMOKE = f"--quick-test --quick-steps 6 --init-adapter {ADAPTER}"
NANO = "--judge-provider openai --judge-model gpt-5.4-nano-2026-03-17"


def log(msg):
    line = f"{time.strftime('%F %T')} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def run(cmd, check=False, timeout=None, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL, **kw)
    if check and r.returncode != 0:
        raise RuntimeError(f"{cmd if isinstance(cmd, str) else ' '.join(cmd)} -> {r.returncode}: {r.stderr[-800:]}")
    return r


def vjson(*args):
    r = run([VESSL, *args, "-o", "json"], check=True, timeout=120)
    return json.loads(r.stdout)


def ssh(cmd, timeout=600, check=True):
    return run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30", HOST, cmd],
               check=check, timeout=timeout)


def find_workspace():
    for ws in vjson("workspace", "list"):
        if ws.get("name") == NAME or NAME in json.dumps(ws):
            return ws
    return None


def slug_of(ws):
    ws = ws.get("workspace", ws)  # list/show JSON nests the fields under "workspace"
    for k in ("slug", "id", "workspace_slug"):
        if ws.get(k):
            return str(ws[k])
    raise RuntimeError(f"no slug in {ws}")


def wait_for_capacity_and_create():
    while True:
        existing = find_workspace()
        if existing:
            slug = slug_of(existing)
            state = str((existing.get("workspace") or existing).get("state", "")).lower()
            log(f"workspace {slug} exists, state={state}")
            if state in ("stopping", "pausing"):
                time.sleep(30)  # 2026-12-19: a pause still in progress was taken for a running workspace
                continue
            if state in ("standby", "paused", "stopped"):
                r = run([VESSL, "workspace", "start", slug], timeout=180)
                log(f"start rc={r.returncode}: {(r.stdout + r.stderr).strip()[-300:]}")
                if r.returncode != 0 or "error" in (r.stdout + r.stderr).lower():
                    time.sleep(120)  # no capacity yet; retry
                    continue
            return slug
        avail = ""
        r = run([VESSL, "resource-spec", "list"], timeout=120)
        for line in r.stdout.splitlines():
            cols = line.split("\t")
            if cols and cols[0] == SPEC:
                avail = cols[-1].strip()
        log(f"a100x1={avail or '?'}")
        if avail and avail != "unavailable":
            r = run(CREATE, timeout=180)
            log(f"create rc={r.returncode}: {(r.stdout + r.stderr).strip()[-400:]}")
            if r.returncode == 0 and "error" not in (r.stdout + r.stderr).lower():
                run(["osascript", "-e", 'display notification "A100 workspace created; smoke test starting" '
                     'with title "VESSL" sound name "Glass"'])
                time.sleep(10)
                ws = find_workspace()
                if ws:
                    return slug_of(ws)
        time.sleep(120)


def ssh_endpoint(detail):
    """Find host and port in the workspace JSON: endpoints[] entry named "ssh" (observed 2026-12-13), else search."""
    for ep in detail.get("endpoints") or []:
        if ep.get("name") == "ssh" and ep.get("host") and ep.get("port"):
            return ep["host"], int(ep["port"]), "root"
    text = json.dumps(detail)
    m = re.search(r"ssh\s+(?:-[^\s]+\s+\S+\s+)*?-p\s*(\d+)\s+(\w+)@([\w.\-]+)", text)
    if m:
        return m.group(3), int(m.group(1)), m.group(2)
    m = re.search(r"ssh\s+(\w+)@([\w.\-]+)\s+-p\s*(\d+)", text)
    if m:
        return m.group(2), int(m.group(3)), m.group(1)
    host = port = None

    def walk(o, ctx=""):
        nonlocal host, port
        if isinstance(o, dict):
            for k, v in o.items():
                kl = (ctx + "." + k).lower()
                if "ssh" in kl and isinstance(v, (str, int)):
                    if ("host" in k.lower() or "endpoint" in k.lower() or "address" in k.lower()) and isinstance(v, str):
                        if ":" in v and v.rsplit(":", 1)[1].isdigit():
                            host, port = v.rsplit(":", 1)[0], int(v.rsplit(":", 1)[1])
                        elif host is None:
                            host = v
                    if "port" in k.lower() and str(v).isdigit():
                        port = int(v)
                walk(v, kl)
        elif isinstance(o, list):
            for v in o:
                walk(v, ctx)

    walk(detail)
    if host and port:
        return host, port, "root"
    return None


def _redacted(detail):
    """workspace show JSON with access tokens blanked (the Jupyter URL carries ?token=...); never save it raw."""
    return json.loads(re.sub(r"(token=)[A-Za-z0-9_\-]+", r"\1REDACTED", json.dumps(detail)))


def wait_running(slug, t_create):
    while True:
        detail = vjson("workspace", "show", slug)
        state = str((detail.get("workspace") or {}).get("state") or detail.get("state") or "").lower()
        ep = ssh_endpoint(detail)
        log(f"state={state or '?'} endpoint={ep}")
        if ep and state not in ("", "scheduling", "initializing", "pending", "creating", "starting", "stopping", "pausing"):
            with open(os.path.join(OUT, "workspace_show.json"), "w") as f:
                json.dump(_redacted(detail), f, indent=1)
            return ep
        if any(s in state for s in ("fail", "error", "terminat")):
            raise RuntimeError(f"workspace state {state}")
        if time.time() - t_create > 1800:
            with open(os.path.join(OUT, "workspace_show.json"), "w") as f:
                json.dump(_redacted(detail), f, indent=1)
            raise RuntimeError("workspace not reachable after 30 min (see smoke_logs/workspace_show.json)")
        time.sleep(20)


def write_ssh_config(host, port, user):
    path = os.path.expanduser("~/.ssh/config")
    cfg = open(path).read()
    cfg = re.sub(rf"(?ms)^# BEGIN {HOST}.*?^# END {HOST}\n?", "", cfg)
    block = (f"# BEGIN {HOST} (written by vessl/auto_smoke.py; host/port can change after pause/resume)\n"
             f"Host {HOST}\n    HostName {host}\n    Port {port}\n    User {user}\n    IdentityFile {KEY}\n"
             f"    IdentitiesOnly yes\n    StrictHostKeyChecking accept-new\n    ServerAliveInterval 30\n# END {HOST}\n")
    with open(path, "w") as f:
        f.write(cfg.rstrip("\n") + "\n\n" + block)
    log(f"ssh config: {HOST} -> {user}@{host}:{port}")


def wait_ssh():
    for _ in range(40):
        if ssh("true", timeout=60, check=False).returncode == 0:
            return
        time.sleep(15)
    raise RuntimeError("ssh never came up")


def launch(name, extra):
    ssh(f"bash /root/repo/vessl/launch.sh {name} {extra}", timeout=60)


def wait_runs(names, t_create, limit_s=3600):
    t0 = time.time()
    while True:
        done = []
        for n in names:
            r = ssh(f"grep -a '^EXIT' /root/runs/{n}/train.log || true", timeout=60, check=False)
            if r.stdout.strip():
                done.append((n, r.stdout.strip()))
        if len(done) == len(names):
            for n, e in done:
                log(f"{n}: {e}")
            bad = [n for n, e in done if e.strip() != "EXIT 0"]
            if bad:
                raise RuntimeError(f"runs failed: {bad} (see smoke_logs/runs/<name>/train.log)")
            return
        if time.time() - t0 > limit_s or time.time() - t_create > GPU_CAP_S:
            raise RuntimeError(f"runs {names} not finished in time")
        time.sleep(30)


def wait_evals(names, t_create, limit_s=3600):
    t0 = time.time()
    while True:
        r = ssh("grep -a -H '^EXIT' " + " ".join(f"/root/eval/logs/{n}.log" for n in names) + " 2>/dev/null || true",
                timeout=60, check=False)
        lines = [l for l in r.stdout.splitlines() if "EXIT" in l]
        if len(lines) == len(names):
            for l in lines:
                log(l)
            if any(not l.endswith("EXIT 0") for l in lines):
                raise RuntimeError("eval smoke failed (see smoke_logs/2026-12-14/eval/)")
            return
        if time.time() - t0 > limit_s or time.time() - t_create > GPU_CAP_S:
            raise RuntimeError(f"eval smoke {names} not finished in time")
        time.sleep(30)


def fetch_logs():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.join(OUT, "runs"), exist_ok=True)
    run(f"ssh -o BatchMode=yes {HOST} 'cd /root/runs 2>/dev/null && find . -name \"*.log\" -o -name \"cmd.sh\" | tar -czf - -T -' "
        f"| tar -xzf - -C '{os.path.join(OUT, 'runs')}'", shell=True, timeout=300)
    os.makedirs(os.path.join(OUT, "eval"), exist_ok=True)
    run(f"ssh -o BatchMode=yes {HOST} 'cd /root/eval 2>/dev/null && ls logs/*.log *_smoke.json 2>/dev/null | tar -czf - -T -' "
        f"| tar -xzf - -C '{os.path.join(OUT, 'eval')}'", shell=True, timeout=300)
    r = ssh("cat /root/setup.log 2>/dev/null; nvidia-smi; pip list 2>/dev/null | grep -iE '^(torch|transformers|peft|flash-linear)'",
            timeout=120, check=False)
    with open(os.path.join(OUT, "env.txt"), "w") as f:
        f.write(r.stdout + r.stderr)


def main():
    os.makedirs(OUT, exist_ok=True)
    log("auto_smoke start")
    slug = wait_for_capacity_and_create()
    t_create = time.time()
    log(f"workspace slug={slug}")
    try:
        host, port, user = wait_running(slug, t_create)
        write_ssh_config(host, port, user)
        wait_ssh()
        run(["bash", os.path.join(REPO, "vessl", "sync.sh"), HOST], check=True, timeout=600)
        log("synced")
        r = ssh("bash /root/repo/vessl/setup.sh > /root/setup.log 2>&1; tail -5 /root/setup.log", timeout=2400, check=False)
        log(f"setup: {r.stdout.strip()[-500:]}")
        if "setup done" not in r.stdout:
            raise RuntimeError("setup.sh failed; see smoke_logs/env.txt")

        launch("smoke_nano54", f"{SMOKE} {NANO}")
        wait_runs(["smoke_nano54"], t_create)
        ssh("bash /root/repo/vessl/launch_eval.sh evs_sft --kind sft --name smoke_sft --prompts eval --max-examples 24",
            timeout=60)
        ssh("bash /root/repo/vessl/launch_eval.sh evs_grpo --kind grpo --name smoke_grpo --adapter /root/runs/smoke_nano54 "
            "--prompts paired --max-examples 24", timeout=60)
        wait_evals(["evs_sft", "evs_grpo"], t_create)
        log("all smoke checks finished")
    except Exception as e:
        log(f"ERROR: {type(e).__name__}: {e}")
    finally:
        try:
            fetch_logs()
            log("logs copied to vessl/smoke_logs/")
        except Exception as e:
            log(f"log fetch failed: {e}")
        r = run([VESSL, "workspace", "pause", slug], timeout=180)
        log(f"pause rc={r.returncode}: {(r.stdout + r.stderr).strip()[-300:]}")
        if r.returncode != 0:
            r = run([VESSL, "workspace", "pause", slug], timeout=180)
            log(f"pause retry rc={r.returncode}: {(r.stdout + r.stderr).strip()[-300:]}")
        log(f"GPU time ~{(time.time() - t_create) / 3600:.2f} h (~${(time.time() - t_create) / 3600 * 1.77:.2f})")
        run(["osascript", "-e", 'display notification "Smoke test done; workspace paused" with title "VESSL"'])


if __name__ == "__main__":
    sys.exit(main())
