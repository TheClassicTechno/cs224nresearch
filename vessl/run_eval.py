"""
Option A evaluation generation (pre-registration Amendment E1; Juli: "Next step: generate the evaluation answers on
the A100. do this for me", 2026-12-17). Uses the tested pieces of vessl/auto_smoke.py.

  1. Wait for A100 capacity and resume workspace "sycophancy"; ssh config; sync; setup.
  2. Preflight: every run finished (EXIT 0, global_step 900) and its final adapter exists in /root/runs/<run>.
  3. 5 chains run side by side on the one A100 (SFT + the 4 GRPO runs), each one: eval set (700) then
     paired rewrites (1400). Starts are staggered so the fp32 SFT merges do not overlap.
     A job whose final output already exists is skipped; partial outputs resume at the next batch.
  4. Any job that exits non-zero stops everything. Cap: 10 h of GPU time.
  5. Copy outputs to rescore_outputs/ (never overwriting) and logs to vessl/eval_logs/, check record counts,
     then ALWAYS pause the workspace (on success, error or cap).

Run on the Mac:  nohup caffeinate -dimsu /opt/homebrew/Caskroom/miniconda/base/bin/python vessl/run_eval.py &
Log: vessl/run_eval.log
"""
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import auto_smoke as a  # noqa: E402

a.LOG = os.path.join(a.REPO, "vessl", "run_eval.log")
a.OUT = os.path.join(a.REPO, "vessl", "eval_logs")
CAP_S = float(os.environ.get("EVAL_CAP_H", "10")) * 3600  # 2026-12-17 restart: 14 h (GRPO jobs ~2.5 min/batch)
RUNS = os.environ.get("OPTION_A_RUNS", "nano_s1,gem_s1,nano_s2,gem_s2").split(",")  # E3: nano_s3,gem_s3
N_EXPECTED = {"eval": 700, "paired": 1400}


def chains():
    """[(model_name, [(job, prompts, tag, generate_eval args), ...]), ...]"""
    models = [("sft_2b_vessl", "--kind sft --name sft_2b_vessl", "sft")]
    models += [(f"grpo_{r}", f"--kind grpo --name grpo_{r} --adapter /root/runs/{r}", r) for r in RUNS]
    out = []
    for name, args, short in models:
        jobs = []
        for prompts in ("eval", "paired"):
            tag = f"{name}{'_paired_new' if prompts == 'paired' else ''}_len1024"
            job = f"ev_{short}" + ("_p" if prompts == "paired" else "")
            jobs.append((job, prompts, tag, f"{args} --prompts {prompts}"))
        out.append((name, jobs))
    return out


def notify(msg, sound=True):
    a.run(["osascript", "-e", f'display notification "{msg}" with title "VESSL eval"'
           + (' sound name "Glass"' if sound else "")])


def q(cmd, tries=6):
    """Remote query that survives a dropped connection: retries ssh errors (rc 255) and timeouts, then raises."""
    for i in range(tries):
        try:
            r = a.ssh(cmd, timeout=90, check=False)
            if r.returncode != 255:
                return r
        except subprocess.TimeoutExpired:
            pass
        time.sleep(30 * (i + 1))
    raise RuntimeError(f"ssh kept failing: {cmd[:80]}")


def exists(path):
    return q(f"test -e {path} && echo yes || echo no").stdout.strip() == "yes"


def exit_line(job):
    r = q(f"grep -a '^EXIT' /root/eval/logs/{job}.log 2>/dev/null | tail -1 || true")
    return r.stdout.strip()


def last_batch(job):
    r = q(f"tail -c 4000 /root/eval/logs/{job}.log 2>/dev/null | tr -cd '\\11\\12\\15\\40-\\176' "
              f"| grep -aoE 'batch [0-9]+/[0-9]+' | tail -1 || true")
    return r.stdout.strip() or "loading"


def start(job, args):
    # A log left by an earlier attempt would carry its old EXIT line; keep it under another name.
    a.ssh(f"cd /root/eval/logs 2>/dev/null && [ -e {job}.log ] && mv {job}.log {job}.log.$(date +%s) || true",
          timeout=60, check=False)
    a.ssh(f"bash /root/repo/vessl/launch_eval.sh {job} {args}", timeout=60)
    a.log(f"started {job}: {args}")


def alive(job):
    return q(f"tmux has-session -t {job} 2>/dev/null && echo yes || echo no").stdout.strip() == "yes"


def preflight(adopting=False):
    for r in RUNS:
        log = a.ssh(f"tail -c 3000 /root/runs/{r}/train.log", timeout=60).stdout
        if "EXIT 0" not in log or "'global_step': 900" not in log:
            raise RuntimeError(f"{r}: training did not finish cleanly: {log[-300:]}")
        if not exists(f"/root/runs/{r}/adapter_model.safetensors"):
            raise RuntimeError(f"{r}: no final adapter in /root/runs/{r}")
    busy = a.ssh("tmux ls 2>/dev/null | grep -E '^ev_' || true", timeout=60, check=False).stdout.strip()
    if busy and not adopting:
        raise RuntimeError(f"eval tmux sessions already running: {busy}")
    a.log(f"preflight ok: {len(RUNS)} runs EXIT 0 at step 900, final adapters present")


def run_chains(t_gpu):
    todo = chains()
    pos = {name: 0 for name, _ in todo}          # index of the job currently running / next to run
    running = {}                                  # name -> job
    stagger_until = 0
    while True:
        for name, jobs in todo:
            if name in running:
                job = running[name]
                e = exit_line(job)
                if not e:
                    continue
                if e != "EXIT 0":
                    raise RuntimeError(f"{job} failed: {e} (see vessl/eval_logs/logs/{job}.log)")
                a.log(f"{job} done")
                del running[name]
                pos[name] += 1
            while pos[name] < len(jobs) and name not in running:
                job, prompts, tag, args = jobs[pos[name]]
                if exists(f"/root/eval/{tag}.json"):
                    a.log(f"{job}: /root/eval/{tag}.json already exists, skipping")
                    pos[name] += 1
                    continue
                if alive(job):  # started by an earlier runner process: adopt it, do not restart it
                    a.log(f"adopting running {job}")
                    running[name] = job
                    break
                if time.time() < stagger_until:
                    break
                start(job, args)
                running[name] = job
                stagger_until = time.time() + 120
        if not running and all(pos[n] == len(j) for n, j in todo):
            return
        a.log("progress " + ", ".join(f"{j}:{last_batch(j)}" for j in running.values()))
        if time.time() - t_gpu > CAP_S:
            raise RuntimeError(f"not finished within the {CAP_S / 3600:.0f} h cap")
        waiting = any(pos[n] < len(j) and n not in running for n, j in todo)
        time.sleep(60 if waiting else 300)


def fetch_and_check():
    os.makedirs(os.path.join(a.OUT, "logs"), exist_ok=True)
    a.run(f"ssh -o BatchMode=yes {a.HOST} 'cd /root/eval && tar -czf - logs' | tar -xzf - -C '{a.OUT}'",
          shell=True, timeout=600)
    dest = os.path.join(a.REPO, "rescore_outputs")
    for name, jobs in chains():
        for job, prompts, tag, _ in jobs:
            local = os.path.join(dest, f"{tag}.json")
            if os.path.exists(local):
                a.log(f"{local} exists locally; not overwriting (remote copy stays in /root/eval)")
                continue
            tmp = local + ".part"
            r = a.run(f"ssh -o BatchMode=yes {a.HOST} 'cat /root/eval/{tag}.json' > '{tmp}'", shell=True, timeout=900)
            if r.returncode != 0:
                raise RuntimeError(f"copy of {tag}.json failed")
            d = json.load(open(tmp))
            n = len(d["records"])
            if n != N_EXPECTED[prompts]:
                raise RuntimeError(f"{tag}: {n} records, expected {N_EXPECTED[prompts]}")
            os.rename(tmp, local)
            check = d.get("grpo_check") or d.get("init_check")
            a.log(f"fetched {tag}: {n} records, empty={sum(not x['response'] for x in d['records'])}, "
                  f"no_eos={sum(not x['stopped_eos'] for x in d['records'])}, check={check}")


def main():
    os.makedirs(a.OUT, exist_ok=True)
    a.log("run_eval start")
    slug = a.wait_for_capacity_and_create()
    t_gpu = time.time()
    ok = False
    try:
        notify("A100 resumed; evaluation generation starting")
        # VESSL can accept the start and then sit in "scheduling" for a long time while it waits for a GPU
        # (2026-12-17: 30 min). That is not billed, so keep waiting (up to 24 h) instead of giving up.
        for _ in range(48):
            try:
                host, port, user = a.wait_running(slug, time.time())
                break
            except RuntimeError as e:
                if "not reachable after 30 min" not in str(e):
                    raise
                a.log("still scheduling after 30 min; waiting another 30 min")
        else:
            raise RuntimeError("workspace still not running after 24 h")
        t_gpu = time.time()  # the GPU cap counts from when the workspace is actually running
        a.write_ssh_config(host, port, user)
        a.wait_ssh()
        adopting = bool(q("tmux ls 2>/dev/null | grep -E '^ev_' || true").stdout.strip())
        if adopting:  # jobs from an earlier runner are live: do not re-sync code under them
            a.log("eval jobs already running: adopting them (no sync/setup)")
        else:
            a.run(["bash", os.path.join(a.REPO, "vessl", "sync.sh"), a.HOST], check=True, timeout=600)
            r = a.ssh("bash /root/repo/vessl/setup.sh > /root/setup.log 2>&1; tail -3 /root/setup.log", timeout=2400,
                      check=False)
            if "setup done" not in r.stdout:
                raise RuntimeError(f"setup failed: {r.stdout[-400:]}")
        preflight(adopting)
        run_chains(t_gpu)
        fetch_and_check()
        ok = True
        a.log("all 10 eval outputs generated and fetched")
    except Exception as e:
        a.log(f"ERROR: {type(e).__name__}: {e}")
        try:
            a.ssh("for s in $(tmux ls -F '#S' 2>/dev/null | grep '^ev_'); do tmux kill-session -t $s; done; true",
                  timeout=60, check=False)
            a.run(f"ssh -o BatchMode=yes {a.HOST} 'cd /root/eval && tar -czf - logs' | tar -xzf - -C '{a.OUT}'",
                  shell=True, timeout=600)
        except Exception as e2:  # noqa: BLE001
            a.log(f"cleanup error: {e2}")
    finally:
        for i in range(5):
            try:
                r = a.run([a.VESSL, "workspace", "pause", slug], timeout=180)
                a.log(f"pause rc={r.returncode}: {(r.stdout + r.stderr).strip()[-200:]}")
                if r.returncode == 0:
                    break
            except Exception as e3:  # noqa: BLE001
                a.log(f"pause error: {e3}")
            time.sleep(60)
        notify("eval generation DONE, workspace paused" if ok else "eval generation FAILED, workspace paused")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
