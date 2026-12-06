"""High-speed accelerated downloader, MD5 verifier, extractor, and auditor for ISLES 2022 (Zenodo 7153326).

Uses 16-connection aria2c when available (with automatic resume & retries), or a multi-threaded
HTTP Range fallback, supporting direct Zenodo download and optional Hugging Face mirror via HF_ENDPOINT.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import zipfile

import requests

RECORD_URL = "https://zenodo.org/records/7153326"
DOWNLOAD_URL = "https://zenodo.org/api/records/7153326/files/ISLES-2022.zip/content"
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
HF_MIRROR_URL = f"{HF_ENDPOINT}/datasets/wuliwuling/ISLES/resolve/main/ISLES-2022.zip"
EXPECTED_MD5 = "302ee280373cdd5c190ab763d72a7a50"
EXPECTED_LICENSE = "CC BY 4.0"


def md5_file(path: pathlib.Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


USER_AGENT = "python-requests/2.31.0"


def probe_speed(url: str, env: dict[str, str], probe_bytes: int = 2 * 1024 * 1024) -> float:
    """Measure download throughput (bytes/sec) for a small range probe."""
    cmd = [
        "curl",
        "-s",
        "-L",
        "-A",
        USER_AGENT,
        "-r",
        f"0-{probe_bytes - 1}",
        "--max-time",
        "10",
        "-o",
        "/dev/null",
        "-w",
        "%{http_code} %{speed_download}",
        url,
    ]
    try:
        out = subprocess.check_output(cmd, env=env, text=True, stderr=subprocess.DEVNULL).strip()
        parts = out.split()
        if len(parts) == 2 and parts[0] in ("200", "206"):
            return float(parts[1])
    except Exception:
        pass
    return 0.0


def load_turbo_env(base_env: dict[str, str]) -> dict[str, str]:
    turbo_script = pathlib.Path("/etc/network_turbo")
    if not turbo_script.exists():
        return dict(base_env)
    try:
        out = subprocess.check_output(
            ["bash", "-c", "source /etc/network_turbo >/dev/null 2>&1 && env"],
            env=base_env,
            text=True,
        )
        new_env = dict(base_env)
        for line in out.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                new_env[k] = v
        return new_env
    except Exception:
        return dict(base_env)


def choose_fastest_env(url: str, route: str) -> tuple[dict[str, str], str]:
    direct_env = {
        k: v
        for k, v in os.environ.items()
        if k.lower() not in ("http_proxy", "https_proxy", "all_proxy", "download_proxy")
    }
    if route == "direct":
        return direct_env, "direct"
    turbo_env = load_turbo_env(direct_env)
    if route == "turbo":
        return turbo_env, "turbo"

    speed_direct = probe_speed(url, direct_env)
    speed_turbo = probe_speed(url, turbo_env)
    print(
        f"[BENCH] direct={speed_direct / 1e6:.2f} MB/s | turbo={speed_turbo / 1e6:.2f} MB/s",
        flush=True,
    )
    if speed_turbo > speed_direct * 1.15:
        return turbo_env, "turbo"
    return direct_env, "direct"


def download_with_aria2c(url: str, dest: pathlib.Path, env: dict[str, str], connections: int = 16) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "aria2c",
        "-c",
        "-x",
        str(connections),
        "-s",
        str(connections),
        "-k",
        "4M",
        f"--user-agent={USER_AGENT}",
        "--file-allocation=none",
        "--max-tries=50",
        "--retry-wait=3",
        "--connect-timeout=20",
        "--timeout=60",
        "--summary-interval=15",
        "--console-log-level=notice",
        "-d",
        str(dest.parent),
        "-o",
        dest.name,
        url,
    ]
    print(f"[INFO] Running aria2c ({connections} connections): {dest}", flush=True)
    subprocess.run(cmd, env=env, check=True)


def download_with_parallel_ranges(
    url: str,
    dest: pathlib.Path,
    env: dict[str, str],
    workers: int = 12,
    chunk_mb: int = 16,
) -> None:
    """Fallback multi-threaded HTTP Range downloader with per-chunk retries."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    proxies = {}
    if env.get("http_proxy"):
        proxies["http"] = env["http_proxy"]
    if env.get("https_proxy"):
        proxies["https"] = env["https_proxy"]

    head = requests.head(url, allow_redirects=True, timeout=30, proxies=proxies)
    head.raise_for_status()
    total = int(head.headers.get("Content-Length", "0"))
    if total <= 0:
        raise RuntimeError("Could not determine Content-Length for parallel download")

    chunk_size = chunk_mb * 1024 * 1024
    ranges = [(start, min(start + chunk_size - 1, total - 1)) for start in range(0, total, chunk_size)]
    with dest.open("wb") as f:
        f.truncate(total)

    completed = 0
    t0 = time.time()

    def fetch_range(idx_range: tuple[int, tuple[int, int]]) -> int:
        idx, (start, end) = idx_range
        for attempt in range(1, 11):
            try:
                r = requests.get(
                    url,
                    headers={"Range": f"bytes={start}-{end}"},
                    timeout=60,
                    proxies=proxies,
                )
                r.raise_for_status()
                data = r.content
                if len(data) != (end - start + 1):
                    raise IOError(f"Short read {len(data)} != {end - start + 1}")
                with dest.open("r+b") as handle:
                    handle.seek(start)
                    handle.write(data)
                return len(data)
            except Exception as exc:
                if attempt == 10:
                    raise RuntimeError(f"Chunk {idx} ({start}-{end}) failed after 10 attempts: {exc}") from exc
                time.sleep(min(2 * attempt, 10))
        return 0

    print(
        f"[INFO] Parallel range download ({workers} workers, {len(ranges)} chunks, {total / 1e6:.2f} MB)",
        flush=True,
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for nbytes in pool.map(fetch_range, enumerate(ranges)):
            completed += nbytes
            elapsed = max(time.time() - t0, 1e-3)
            print(
                f"[PROGRESS] {completed / 1e6:.1f}/{total / 1e6:.1f} MB "
                f"({100.0 * completed / total:.1f}%) | avg={completed / elapsed / 1e6:.2f} MB/s",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--route", choices=["auto", "direct", "turbo"], default="auto")
    parser.add_argument("--connections", type=int, default=16)
    parser.add_argument("--url", default=HF_MIRROR_URL, help="Download URL (verified against official Zenodo MD5)")
    args = parser.parse_args()
    download_url = args.url

    project_root = pathlib.Path(__file__).resolve().parents[1]
    data_dir = project_root / "data" / "isles2022"
    zip_path = data_dir / "ISLES-2022.zip"
    extract_dir = data_dir / "raw"

    # Skip re-download if archive is already present and matches MD5
    if zip_path.exists() and zip_path.stat().st_size > 1_000_000_000:
        if md5_file(zip_path) == EXPECTED_MD5:
            print("[INFO] Valid archive already on disk; skipping download.", flush=True)
        else:
            print("[WARN] Partial/corrupt archive detected; resuming/redownloading.", flush=True)
            env, chosen_route = choose_fastest_env(download_url, args.route)
            print(f"[INFO] Selected route: {chosen_route} | URL: {download_url}", flush=True)
            if shutil.which("aria2c"):
                download_with_aria2c(download_url, zip_path, env, connections=args.connections)
            else:
                download_with_parallel_ranges(download_url, zip_path, env, workers=min(args.connections, 12))
    else:
        if zip_path.exists() and zip_path.stat().st_size == 0:
            zip_path.unlink()
        env, chosen_route = choose_fastest_env(download_url, args.route)
        print(f"[INFO] Selected route: {chosen_route} | URL: {download_url}", flush=True)
        if shutil.which("aria2c"):
            download_with_aria2c(download_url, zip_path, env, connections=args.connections)
        else:
            download_with_parallel_ranges(download_url, zip_path, env, workers=min(args.connections, 12))

    actual_md5 = md5_file(zip_path)
    print(f"[INFO] MD5 check: actual={actual_md5} expected={EXPECTED_MD5}", flush=True)
    if actual_md5 != EXPECTED_MD5:
        print("[ERROR] MD5 checksum mismatch! Aborting extraction.", file=sys.stderr, flush=True)
        sys.exit(1)

    extract_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Extracting {zip_path} -> {extract_dir}", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
        member_count = len(zf.namelist())
    print(f"[INFO] Extracted {member_count} entries.", flush=True)

    audit_path = project_root / "data" / "download_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}
    audit["isles_2022"] = {
        "record_url": RECORD_URL,
        "download_url": download_url,
        "license": EXPECTED_LICENSE,
        "archive_path": str(zip_path),
        "extract_dir": str(extract_dir),
        "size_bytes": zip_path.stat().st_size,
        "md5": actual_md5,
        "extracted_entries": member_count,
        "verified_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[DONE] ISLES 2022 verified and audited at {audit_path}", flush=True)


if __name__ == "__main__":
    main()
