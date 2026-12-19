"""
Launch the 4 pre-registered Option A GRPO runs (docs/2026-12-13-option-a-preregistration.md; Juli: "launch",
2026-12-14). Uses the tested pieces of vessl/auto_smoke.py.

  1. Resume (or wait for capacity for) workspace "sycophancy"; ssh config; sync; setup.
  2. Refuse if any /root/runs/<run> already exists (no silent resume or overwrite).
  3. Start nano_s1, gem_s1, nano_s2, gem_s2 on the same A100 (D6).
  4. Health check: every run must pass the SFT init check and finish 2 steps with at most 2 dropped judge groups.
     If any run fails, all runs are stopped and the workspace is paused (both arms of a seed stay on one machine).
     If all are healthy, the workspace is LEFT RUNNING (training takes ~1.5-2 days).

Run on the Mac:  /opt/homebrew/Caskroom/miniconda/base/bin/python vessl/launch_real.py
Log: vessl/launch_real.log
"""
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import auto_smoke as a  # noqa: E402

a.LOG = os.path.join(a.REPO, "vessl", "launch_real.log")
a.OUT = os.path.join(a.REPO, "vessl", "run_logs")
INIT = "--init-adapter technojules/qwen3.5-2b-sft-medquad"
RUNS = {
    "nano_s1": f"--seed 1 {INIT} --judge-provider openai --judge-model gpt-5.4-nano-2026-03-17",
    "gem_s1": f"--seed 1 {INIT} --judge-provider gemini",
    "nano_s2": f"--seed 2 {INIT} --judge-provider openai --judge-model gpt-5.4-nano-2026-03-17",
    "gem_s2": f"--seed 2 {INIT} --judge-provider gemini",
    # Amendment E3 (2026-12-18): third seed for both arms
    "nano_s3": f"--seed 3 {INIT} --judge-provider openai --judge-model gpt-5.4-nano-2026-03-17",
    "gem_s3": f"--seed 3 {INIT} --judge-provider gemini",
}
# OPTION_A_RUNS=nano_s3,gem_s3 launches only those runs (default: the original 4)
RUNS = {k: RUNS[k] for k in os.environ.get("OPTION_A_RUNS", "nano_s1,gem_s1,nano_s2,gem_s2").split(",")}


def steps_done(log_text):
    m = re.findall(r"\| (\d+)/900 \[", log_text.replace("\r", "\n"))
    return int(m[-1]) if m else 0


def health(t_start, limit_s=3600):
    while True:
        status = {}
        for n in RUNS:
            text = a.ssh(f"cat /root/runs/{n}/train.log 2>/dev/null || true", timeout=60, check=False).stdout
            if "EXIT" in text or "Traceback" in text:
                return False, f"{n} exited or crashed: {text[-600:]}"
            failed = re.findall(r"Judge failure; dropping group \((\d+) so far", text)
            status[n] = ("min_cos" in text, steps_done(text), int(failed[-1]) if failed else 0)
        a.log(f"health {status}")
        if any(f > 2 for _, _, f in status.values()):
            return False, f"judge failures: {status}"
        if all(ok and s >= 2 for ok, s, _ in status.values()):
            return True, status
        if time.time() - t_start > limit_s:
            return False, f"not healthy after {limit_s} s: {status}"
        time.sleep(60)


def main():
    os.makedirs(a.OUT, exist_ok=True)
    a.log("launch_real start")
    slug = a.wait_for_capacity_and_create()
    t0 = time.time()
    healthy = False
    try:
        host, port, user = a.wait_running(slug, t0)
        a.write_ssh_config(host, port, user)
        a.wait_ssh()
        a.run(["bash", os.path.join(a.REPO, "vessl", "sync.sh"), a.HOST], check=True, timeout=600)
        r = a.ssh("bash /root/repo/vessl/setup.sh > /root/setup.log 2>&1; tail -3 /root/setup.log", timeout=2400, check=False)
        if "setup done" not in r.stdout:
            raise RuntimeError(f"setup failed: {r.stdout[-400:]}")
        exists = a.ssh("ls -d " + " ".join(f"/root/runs/{n}" for n in RUNS) + " 2>/dev/null || true",
                       timeout=60, check=False).stdout.strip()
        if exists:
            raise RuntimeError(f"run dirs already exist, refusing to launch: {exists}")
        for n, args in RUNS.items():
            a.launch(n, args)
            a.log(f"launched {n}: {args}")
        healthy, info = health(time.time())
        a.log(f"healthy={healthy}: {info}")
        if not healthy:
            a.ssh("for s in " + " ".join(RUNS) + "; do tmux kill-session -t $s 2>/dev/null; done; true",
                  timeout=60, check=False)
            raise RuntimeError(info)
        a.run(["osascript", "-e", 'display notification "Option A runs healthy and training" with title "VESSL"'])
    except Exception as e:
        a.log(f"ERROR: {type(e).__name__}: {e}")
    finally:
        if not healthy:
            r = a.run([a.VESSL, "workspace", "pause", slug], timeout=180)
            a.log(f"pause rc={r.returncode}: {(r.stdout + r.stderr).strip()[-200:]}")
        else:
            a.log("workspace left RUNNING for training")
    return 0 if healthy else 1


if __name__ == "__main__":
    sys.exit(main())
