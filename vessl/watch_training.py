"""
Watch the 4 Option A runs (started by vessl/launch_real.py) from the Mac, every 10 min.
  - Any run that crashes (EXIT != 0 or a Traceback): macOS notification + log line. The other runs keep going.
  - All 4 finished with EXIT 0: copy train logs to vessl/run_logs/, PAUSE the workspace, notify.
  - All 4 ended (some failed): copy logs and pause too, so an idle A100 never bills.
Start (survives the terminal/session closing; caffeinate keeps the Mac awake while it runs):
    nohup caffeinate -i /opt/homebrew/Caskroom/miniconda/base/bin/python vessl/watch_training.py >/dev/null 2>&1 &
Log: vessl/watch_training.log
"""
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import auto_smoke as a  # noqa: E402

a.LOG = os.path.join(a.REPO, "vessl", "watch_training.log")
a.OUT = os.path.join(a.REPO, "vessl", "run_logs")
RUNS = os.environ.get("OPTION_A_RUNS", "nano_s1,gem_s1,nano_s2,gem_s2").split(",")
SLUG = os.environ.get("VESSL_SLUG", "wsp-n04u8j09x433")  # recreated 2026-12-17 after the token leak


def notify(msg):
    a.run(["osascript", "-e", f'display notification "{msg}" with title "VESSL Option A" sound name "Glass"'])


def status():
    out = {}
    for n in RUNS:
        # tr keeps ASCII only: a byte cut from a multi-byte progress-bar character broke text decoding (2026-12-14).
        tail = a.ssh(f"tail -c 3000 /root/runs/{n}/train.log | tr -cd '\\11\\12\\15\\40-\\176'",
                     timeout=60, check=False).stdout.replace("\r", "\n")
        ex = re.findall(r"^EXIT (\d+)", tail, re.M)
        prog = re.findall(r"(\d+)/900 \[[^\]]*?([\d.]+)s/step", tail)
        fails = re.findall(r"dropping group \((\d+) so far", tail)
        out[n] = {"exit": int(ex[-1]) if ex else None, "step": int(prog[-1][0]) if prog else None,
                  "s_per_step": float(prog[-1][1]) if prog else None, "crash": "Traceback" in tail,
                  "dropped": int(fails[-1]) if fails else 0}
    return out


def fetch_and_pause(reason):
    os.makedirs(a.OUT, exist_ok=True)
    a.run(f"ssh -o BatchMode=yes {a.HOST} 'cd /root/runs && tar -czf - {' '.join(f'{n}/train.log {n}/cmd.sh' for n in RUNS)}' "
          f"| tar -xzf - -C '{a.OUT}'", shell=True, timeout=600)
    r = a.run([a.VESSL, "workspace", "pause", SLUG], timeout=180)
    a.log(f"{reason}; logs in vessl/run_logs/; pause rc={r.returncode}: {(r.stdout + r.stderr).strip()[-200:]}")
    notify(f"{reason}; workspace paused")


def main():
    a.log("watch_training start")
    warned, ssh_fail = set(), 0
    while True:
        try:
            st = status()
            ssh_fail = 0
        except Exception as e:
            ssh_fail += 1
            a.log(f"status failed ({ssh_fail}): {e}")
            if ssh_fail == 3:
                notify("cannot reach the workspace for 30 min")
            time.sleep(600)
            continue
        a.log(" ".join(f"{n}:{s['step']}@{s['s_per_step']}s drop={s['dropped']} exit={s['exit']}" for n, s in st.items()))
        for n, s in st.items():
            bad = (s["exit"] not in (None, 0)) or (s["crash"] and s["exit"] is None)
            if bad and n not in warned:
                warned.add(n)
                notify(f"{n} FAILED (exit {s['exit']})")
                a.log(f"{n} FAILED: {s}")
        ended = [n for n, s in st.items() if s["exit"] is not None]
        if len(ended) == len(RUNS):
            ok = all(s["exit"] == 0 for s in st.values())
            fetch_and_pause(f"all {len(RUNS)} runs finished OK" if ok else f"all {len(RUNS)} runs ended, some FAILED")
            return
        time.sleep(600)


if __name__ == "__main__":
    main()
