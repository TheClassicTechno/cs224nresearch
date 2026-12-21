"""Resume workspace "sycophancy", copy finished adapters from /root/runs/<run> to local_runs/option_a_adapters/<run>,
check SHA-256 of every file against the remote, then ALWAYS pause.  Usage: python vessl/backup_adapters.py nano_s3 gem_s3"""
import hashlib
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import auto_smoke as a  # noqa: E402

FILES = ["adapter_config.json", "adapter_model.safetensors", "train.log"]
DEST = os.path.join(a.REPO, "local_runs", "option_a_adapters")


def main(runs):
    slug = a.wait_for_capacity_and_create()
    ok = False
    try:
        host, port, user = a.wait_running(slug, time.time())
        a.write_ssh_config(host, port, user)
        a.wait_ssh()
        for r in runs:
            remote = {}
            for line in a.ssh(f"cd /root/runs/{r} && sha256sum {' '.join(FILES)}", timeout=300).stdout.split("\n"):
                if line.strip():
                    h, f = line.split()
                    remote[f] = h
            assert set(remote) == set(FILES), (r, remote)
            os.makedirs(os.path.join(DEST, r), exist_ok=True)
            for f in FILES:
                dst = os.path.join(DEST, r, f)
                a.run(["scp", "-q", f"{a.HOST}:/root/runs/{r}/{f}", dst], check=True, timeout=1800)
                with open(dst, "rb") as fh:
                    local = hashlib.sha256(fh.read()).hexdigest()
                assert local == remote[f], (r, f, local, remote[f])
                a.log(f"backup {r}/{f} sha256={local} OK")
        ok = True
    finally:
        rr = a.run([a.VESSL, "workspace", "pause", slug], timeout=180)
        a.log(f"backup ok={ok}; pause rc={rr.returncode}: {(rr.stdout + rr.stderr).strip()[-200:]}")


if __name__ == "__main__":
    main(sys.argv[1:])
