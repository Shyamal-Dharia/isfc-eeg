#!/usr/bin/env python3
"""Download a password-protected Synology DSM File Station share link.

The BCMI/SJTU dataset links (https://cloud.bcmi.sjtu.edu.cn/sharing/<ID>) are
Synology DSM shares, not plain HTTP directories, so wget/curl on the URL just
returns the web UI. This drives the DSM WebAPI instead: log in against the
share, walk the folder listing, then stream each file.

The API shape below was read off the DSM client JS (webman/modules/FileBrowser)
because it differs from Synology's public FileStation docs: the share session is
identified by a `_sharing_id` parameter (leading underscore), listing is
SYNO.FolderSharing.List v2 with an absolute `folder_path`, and download takes
`path` as a JSON *array*. Everything goes to /fsdownload/webapi/entry.cgi.

The password is never taken as a command-line argument (it would show up in
`ps`). Supply it via --password-file, the SYNO_SHARE_PASSWORD environment
variable, or the interactive prompt.

Examples
--------
python src/download_synology_share.py \
    --url https://cloud.bcmi.sjtu.edu.cn/sharing/BUUpWQREB \
    --password-file ~/.seed_mya_pw --list-only

python src/download_synology_share.py \
    --url https://cloud.bcmi.sjtu.edu.cn/sharing/BUUpWQREB \
    --password-file ~/.seed_mya_pw \
    --dest /scratch/shyamal/eeg/isfc-eeg/data/SEED_MYA --jobs 3
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import queue
import re
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

CHUNK = 1 << 20  # 1 MiB
LIST_PAGE = 1000
API_PATH = "/fsdownload/webapi/entry.cgi"


class SynologyShare:
    def __init__(self, url: str, password: str, timeout: int = 120):
        parsed = urlparse(url)
        self.base = f"{parsed.scheme}://{parsed.netloc}"
        self.share_id = parsed.path.rstrip("/").split("/")[-1]
        self.url = url
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "Mozilla/5.0"
        self._login(password)

    def _post(self, params: dict, **kw):
        resp = self.session.post(self.base + API_PATH, data=params, timeout=self.timeout, **kw)
        resp.raise_for_status()
        return resp

    def _api(self, params: dict) -> dict:
        params = {**params, "_sharing_id": self.share_id}
        out = self._post(params).json()
        if not out.get("success"):
            raise SystemExit(
                f"API {params['api']}.{params['method']} failed: {out.get('error')}"
            )
        return out

    def _login(self, password: str) -> None:
        # Visit the share page first so DSM hands us its initial cookies; the
        # login reply then sets the sharing_sid cookie we ride for everything else.
        self.session.get(self.url, timeout=self.timeout)
        out = self._post({
            "api": "SYNO.Core.Sharing.Login", "method": "login", "version": 1,
            "sharing_id": self.share_id, "password": password,
        }).json()
        if not out.get("success"):
            if (out.get("error") or {}).get("code") == 1001:
                raise SystemExit("Login failed: wrong password for this share.")
            raise SystemExit(f"Login failed: {out}")

    def root(self) -> str:
        """The share's top-level folder name, e.g. '/SEED_MYA'."""
        resp = self._post({
            "api": "SYNO.Core.Sharing.Session", "method": "get", "version": 1,
            "sharing_id": json.dumps(self.share_id),
            "sharing_status": json.dumps("password"),
        })
        # The reply is a JS assignment blob, not JSON, so pick the field out.
        match = re.search(r'"filename"\s*:\s*"([^"]+)"', resp.text)
        if not match:
            raise SystemExit("Could not determine the share's root folder name.")
        return "/" + match.group(1)

    def listdir(self, folder: str) -> list[dict]:
        entries, offset = [], 0
        while True:
            data = self._api({
                "api": "SYNO.FolderSharing.List", "method": "list", "version": 2,
                "folder_path": folder, "offset": offset, "limit": LIST_PAGE,
                "additional": json.dumps(["size", "time", "type"]),
            })["data"]
            batch = data.get("files") or []
            entries.extend(batch)
            offset += len(batch)
            if not batch or offset >= data.get("total", offset):
                return entries

    def walk(self, folder: str) -> list[dict]:
        """Depth-first listing of every file under `folder`."""
        files, stack = [], [folder]
        while stack:
            for item in self.listdir(stack.pop()):
                if item.get("isdir"):
                    stack.append(item["path"])
                else:
                    files.append({
                        "path": item["path"], "name": item["name"],
                        "size": (item.get("additional") or {}).get("size"),
                    })
            print(f"[scan] {len(files)} files, {len(stack)} folders queued...",
                  end="\r", file=sys.stderr)
        print(file=sys.stderr)
        return sorted(files, key=lambda f: f["path"])

    def download(self, remote: str, target: Path, expected: int | None) -> str:
        """Stream one file to `target`, resuming a partial download if present."""
        target.parent.mkdir(parents=True, exist_ok=True)
        if expected is not None and target.exists() and target.stat().st_size == expected:
            return "skipped"

        part = target.with_suffix(target.suffix + ".part")
        have = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        params = {
            "api": "SYNO.FolderSharing.Download", "method": "download", "version": 2,
            "_sharing_id": self.share_id, "path": json.dumps([remote]), "mode": "download",
        }
        with self._post(params, headers=headers, stream=True) as resp:
            if resp.headers.get("content-type", "").startswith("application/json"):
                raise IOError(f"{remote}: server returned {resp.text[:200]}")
            # If the server ignored our Range header, restart from byte 0.
            mode = "ab" if (have and resp.status_code == 206) else "wb"
            if mode == "wb":
                have = 0
            with open(part, mode) as fh:
                for chunk in resp.iter_content(CHUNK):
                    fh.write(chunk)

        got = part.stat().st_size
        if expected is not None and got != expected:
            raise IOError(f"{remote}: got {got} bytes, expected {expected}")
        part.replace(target)
        return "downloaded"


def human(n: int | None) -> str:
    if n is None:
        return "?"
    size = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size:.1f} {unit}"
        size /= 1024


def read_password(args) -> str:
    if args.password_file:
        pw_file = Path(args.password_file).expanduser()
        if not pw_file.exists():
            raise SystemExit(
                f"Password file not found: {pw_file}\n"
                f"Create it with:  cat > {args.password_file}"
                "   (type the password, then Ctrl-D)\n"
                "Or drop --password-file and the script will prompt you."
            )
        return pw_file.read_text().strip()
    if os.environ.get("SYNO_SHARE_PASSWORD"):
        return os.environ["SYNO_SHARE_PASSWORD"]
    return getpass.getpass("Share password: ")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True, help="share URL, e.g. https://host/sharing/ABC123")
    ap.add_argument("--dest", type=Path, help="destination directory (required unless --list-only)")
    ap.add_argument("--password-file", help="file whose first line is the share password")
    ap.add_argument("--list-only", action="store_true", help="list contents and exit")
    ap.add_argument("--jobs", type=int, default=1, help="parallel downloads (default 1)")
    ap.add_argument("--retries", type=int, default=5, help="retries per file (default 5)")
    args = ap.parse_args()

    if not args.list_only and args.dest is None:
        ap.error("--dest is required unless --list-only is given")

    password = read_password(args)
    share = SynologyShare(args.url, password)
    root = share.root()
    print(f"[share] root = {root}", file=sys.stderr)
    files = share.walk(root)
    total = sum(f["size"] or 0 for f in files)
    print(f"{len(files)} files, {human(total)} total\n", file=sys.stderr)

    if args.list_only:
        for f in files:
            print(f"{human(f['size']):>10}  {f['path']}")
        return 0

    args.dest.mkdir(parents=True, exist_ok=True)
    (args.dest / "manifest.json").write_text(json.dumps(files, indent=2, ensure_ascii=False))

    # Strip the share's own top folder so `dest` holds its contents directly.
    prefix = root.strip("/") + "/"

    work = queue.Queue()
    for f in files:
        work.put(f)
    counts = {"downloaded": 0, "skipped": 0, "failed": 0}
    lock = threading.Lock()

    def worker(worker_share: SynologyShare) -> None:
        while True:
            try:
                f = work.get_nowait()
            except queue.Empty:
                return
            rel = f["path"].strip("/")
            rel = rel[len(prefix):] if rel.startswith(prefix) else rel
            target = args.dest / rel
            for attempt in range(1, args.retries + 1):
                try:
                    result = worker_share.download(f["path"], target, f["size"])
                    break
                except Exception as exc:  # network hiccup, short read, bad length
                    if attempt == args.retries:
                        result = "failed"
                        print(f"\n[fail] {rel}: {exc}", file=sys.stderr)
                        break
                    time.sleep(min(2 ** attempt, 30))
            with lock:
                counts[result] += 1
                done = sum(counts.values())
                print(f"[{done}/{len(files)}] {result:<10} {human(f['size']):>10}  {rel}",
                      file=sys.stderr)

    # Each thread needs its own session: requests Sessions are not safe for
    # concurrent streaming, so give every worker its own logged-in share.
    shares = [share] + [SynologyShare(args.url, password)
                        for _ in range(max(0, args.jobs - 1))]
    threads = [threading.Thread(target=worker, args=(s,)) for s in shares]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    print(f"\ndownloaded={counts['downloaded']} skipped={counts['skipped']} "
          f"failed={counts['failed']}", file=sys.stderr)
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
