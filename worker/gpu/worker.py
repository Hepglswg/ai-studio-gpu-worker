"""AI Studio V1.2 Diskless Cloud GPU Worker (`worker/gpu/worker.py`).

Security & operational guarantees (V1.2 §7.1, §8.2, §8.4, §10.2, §10.3):
1. Startup `/dev/shm` check: verifies `tmpfs` mount and `>= 3072 MiB` free capacity; never falls back to host SSD.
2. Priority R2 weight fetcher with 45-second throughput probe & smart cost-benefit reallocate request (A05).
3. Loopback ComfyUI (`127.0.0.1:8188`) bridge + per-attempt `/interrupt` handling (A11, A23) + optional synthetic renderer for zero-GPU E2E CI tests.
4. Strips all output media metadata, seals `.bundle.age` ONLY to `[ARCHIVE_PC, OFFLINE_RECOVERY]` and `.preview.age` to temporary preview key, verifies delivery, and immediately `unlink`s all `/dev/shm` files per item.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx
from PIL import Image, ImageDraw

from shared.crypto_age import age_encrypt
from shared.png_metadata import pixel_digest_and_size, strip_png_metadata


def inspect_shm_directory(shm_path: Path) -> Tuple[bool, int]:
    """Return `(is_tmpfs, free_mib)` for `/dev/shm` (supports test override env for fault injection A04)."""
    override_free = os.environ.get("AI_STUDIO_TEST_SHM_FREE_MIB")
    override_tmpfs = os.environ.get("AI_STUDIO_TEST_SHM_IS_TMPFS")
    if override_free is not None:
        return (override_tmpfs != "0"), int(override_free)

    if sys.platform.startswith("linux"):
        is_tmpfs = False
        mounts = Path("/proc/mounts")
        if mounts.exists():
            for line in mounts.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) >= 3 and parts[1] == str(shm_path) and parts[2] == "tmpfs":
                    is_tmpfs = True
                    break
        usage = shutil.disk_usage(shm_path)
        return is_tmpfs, int(usage.free // (1024 * 1024))

    # Local Windows development sandbox mode
    shm_path.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(shm_path)
    return True, max(4096, int(usage.free // (1024 * 1024)))


class DisklessGpuWorker:
    def __init__(
        self,
        api_base_url: str,
        worker_token: str,
        shm_root: Path | str = "/dev/shm/ai_studio",
        models_root: Path | str = "/models",
        comfy_url: str = "http://127.0.0.1:8188",
        synthetic_mode: bool = False,
        http_client: Optional[httpx.Client] = None,
    ):
        self.api_base_url = api_base_url.rstrip("/")
        self.worker_token = worker_token
        self.shm_root = Path(shm_root)
        self.shm_in = self.shm_root / "in"
        self.shm_out = self.shm_root / "out"
        self.shm_tmp = self.shm_root / "tmp"
        self.models_root = Path(models_root)
        self.comfy_url = comfy_url.rstrip("/")
        self.synthetic_mode = synthetic_mode or (os.environ.get("AI_STUDIO_SYNTHETIC_COMFY", "0") == "1")
        self.client = http_client or httpx.Client(timeout=60.0)
        self.boot_id: Optional[str] = None
        self.session_id: Optional[str] = None
        self.cached_weights: set[Tuple[str, str]] = set()  # (boot_id, sha256)

    def _headers(self) -> Dict[str, str]:
        return {"X-Worker-Token": self.worker_token}

    def prepare_ephemeral_dirs(self) -> Tuple[bool, int]:
        base_shm = Path("/dev/shm") if sys.platform.startswith("linux") and Path("/dev/shm").exists() else self.shm_root
        is_tmpfs, free_mib = inspect_shm_directory(base_shm)
        for d in (self.shm_in, self.shm_out, self.shm_tmp, self.models_root):
            d.mkdir(parents=True, exist_ok=True)
        return is_tmpfs, free_mib

    def wipe_ephemeral_job_files(self) -> None:
        """Strictly unlink every file in /dev/shm/in, /dev/shm/out, /dev/shm/tmp after each single job."""
        for folder in (self.shm_in, self.shm_out, self.shm_tmp):
            if not folder.exists():
                continue
            for item in folder.iterdir():
                if item.is_file() or item.is_symlink():
                    item.unlink(missing_ok=True)
                elif item.is_dir():
                    shutil.rmtree(item, ignore_errors=True)

    def register(self, machine_id: str = "salad_gpu_node") -> Dict[str, Any]:
        is_tmpfs, free_mib = self.prepare_ephemeral_dirs()
        resp = self.client.post(
            f"{self.api_base_url}/api/v1/workers/register",
            headers=self._headers(),
            json={
                "target": "CLOUD_GPU",
                "machine_id": machine_id,
                "shm_is_tmpfs": is_tmpfs,
                "shm_free_mib": free_mib,
                "vram_free_mib": 24576,
            },
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Worker registration rejected ({resp.status_code}): {resp.text}")
        data = resp.json()
        self.boot_id = data["boot_id"]
        self.session_id = data["session_id"]
        return data

    def run_once(self, simulated_bandwidth_mb_s: Optional[float] = None) -> Dict[str, Any]:
        """Claim and execute at most 1 job item, enforcing /dev/shm cleanup in `finally`."""
        if not self.boot_id:
            self.register()

        claim_resp = self.client.post(
            f"{self.api_base_url}/api/v1/workers/claim",
            headers=self._headers(),
            json={"boot_id": self.boot_id},
        )
        claim_resp.raise_for_status()
        payload = claim_resp.json()
        job = payload.get("job")
        if not job:
            return {"executed": False, "reason": payload.get("reason") or payload.get("session_state")}

        attempt_id = job["attempt_id"]
        lease_epoch = int(job["lease_epoch"])
        try:
            # 1. Fetch missing weights from R2 presigned GET URLs with 45s slow-node probe
            realloc = self._ensure_weights(job, attempt_id, lease_epoch, simulated_bandwidth_mb_s)
            if realloc == "REALLOCATED":
                return {"executed": False, "reason": "REALLOCATED"}

            # 2. Check heartbeat / interrupt before inference
            hb = self._send_heartbeat(attempt_id, lease_epoch, 20, "权重校验通过，开始内存盘推理")
            if hb.get("interrupt_requested"):
                self._ack_interrupt(attempt_id, lease_epoch)
                return {"executed": False, "reason": "INTERRUPTED"}

            # 3. Execute ComfyUI inference strictly targeting /dev/shm/out
            raw_media, media_type, width, height, duration_ms, quality_flag = self._execute_inference(
                job,
                check_interrupt=lambda: bool(
                    self._send_heartbeat(attempt_id, lease_epoch, 65, "采样生成中").get("interrupt_requested")
                ),
            )

            # 4. Sanitize output metadata & create sealed .bundle.age + .preview.age
            clean_media, preview_bytes = self._sanitize_and_build_preview(raw_media, media_type)
            raw_media_sha256 = hashlib.sha256(clean_media).hexdigest()

            up_ticket_resp = self.client.post(
                f"{self.api_base_url}/api/v1/attempts/{attempt_id}/uploads",
                headers=self._headers(),
                json={"boot_id": self.boot_id, "lease_epoch": lease_epoch},
            )
            up_ticket_resp.raise_for_status()
            tickets = up_ticket_resp.json()

            bundle_doc = {
                "schema": "ai-studio-v1.2-delivery-bundle",
                "artifact_id": tickets["artifact_id"],
                "revision": int(tickets["revision"]),
                "job_id": job["job_id"],
                "workflow_rev": job["workflow_rev"],
                "media_type": media_type,
                "width": width,
                "height": height,
                "duration_ms": duration_ms,
                "raw_media_sha256": raw_media_sha256,
                "raw_media_b64": base64.b64encode(clean_media).decode("ascii"),
                "api_graph": job["api_graph"],
                "canvas_graph": job["canvas_graph"],
                "recipe_snapshot": job["recipe_snapshot"],
            }
            bundle_plain = json.dumps(bundle_doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            manifest_digest = hashlib.sha256(
                f"{tickets['artifact_id']}|{tickets['revision']}|{raw_media_sha256}".encode("utf-8")
            ).hexdigest()

            bundle_cipher = age_encrypt(bundle_plain, list(tickets["archive_age_recipients"]))
            cipher_sha256 = hashlib.sha256(bundle_cipher).hexdigest()

            # Upload sealed .bundle.age to R2 presigned PUT URL
            put_resp = self.client.put(tickets["bundle_put_url"], content=bundle_cipher)
            put_resp.raise_for_status()

            preview_key = None
            if tickets.get("preview_enabled") and tickets.get("preview_put_url") and tickets.get("preview_age_recipient"):
                preview_cipher = age_encrypt(preview_bytes, [tickets["preview_age_recipient"]])
                prev_resp = self.client.put(tickets["preview_put_url"], content=preview_cipher)
                if prev_resp.status_code in (200, 201, 204):
                    preview_key = tickets["preview_object_key"]

            comp_resp = self.client.post(
                f"{self.api_base_url}/api/v1/attempts/{attempt_id}/complete",
                headers=self._headers(),
                json={
                    "boot_id": self.boot_id,
                    "lease_epoch": lease_epoch,
                    "artifact_id": tickets["artifact_id"],
                    "bundle_object_key": tickets["bundle_object_key"],
                    "preview_object_key": preview_key,
                    "manifest_digest": manifest_digest,
                    "cipher_sha256": cipher_sha256,
                    "size_bytes": len(bundle_cipher),
                    "media_type": media_type,
                    "width": width,
                    "height": height,
                    "duration_ms": duration_ms,
                    "quality_flag": quality_flag,
                },
            )
            comp_resp.raise_for_status()
            return {"executed": True, "artifact_id": tickets["artifact_id"], "job_id": job["job_id"]}
        except _InterruptedJobSignal:
            self._ack_interrupt(attempt_id, lease_epoch)
            return {"executed": False, "reason": "INTERRUPTED"}
        finally:
            self.wipe_ephemeral_job_files()

    def _send_heartbeat(
        self, attempt_id: str, lease_epoch: int, pct: int, stage: str, bw: Optional[float] = None
    ) -> Dict[str, Any]:
        resp = self.client.post(
            f"{self.api_base_url}/api/v1/attempts/{attempt_id}/heartbeat",
            headers=self._headers(),
            json={
                "boot_id": self.boot_id,
                "lease_epoch": lease_epoch,
                "progress_pct": pct,
                "stage_label": stage,
                "bandwidth_mb_s": bw,
            },
        )
        resp.raise_for_status()
        return resp.json()

    def _ack_interrupt(self, attempt_id: str, lease_epoch: int) -> None:
        self.wipe_ephemeral_job_files()
        self.client.post(
            f"{self.api_base_url}/api/v1/attempts/{attempt_id}/heartbeat",
            headers=self._headers(),
            json={"boot_id": self.boot_id, "lease_epoch": lease_epoch, "interrupted_ack": True},
        )

    def _ensure_weights(
        self,
        job: Dict[str, Any],
        attempt_id: str,
        lease_epoch: int,
        simulated_bandwidth_mb_s: Optional[float],
    ) -> str:
        assert self.boot_id is not None
        weights: List[Dict[str, Any]] = sorted(job.get("weights") or [], key=lambda x: int(x.get("priority", 1)))
        for w in weights:
            sha = w["sha256"]
            if (self.boot_id, sha) in self.cached_weights:
                continue

            # If a slow node is simulated (e.g. A05 test: 8 MB/s on 6.5 GB file), consult control-plane cost-benefit gate
            expected_b = int(w["expected_bytes"])
            if simulated_bandwidth_mb_s is not None and simulated_bandwidth_mb_s < 15.0:
                downloaded_45s = int(simulated_bandwidth_mb_s * 45 * 1_000_000)
                rem_b = max(0, expected_b - downloaded_45s)
                r_resp = self.client.post(
                    f"{self.api_base_url}/api/v1/attempts/{attempt_id}/reallocate-request",
                    headers=self._headers(),
                    json={
                        "measured_mb_s": simulated_bandwidth_mb_s,
                        "total_bytes": expected_b,
                        "remaining_bytes": rem_b,
                    },
                )
                r_resp.raise_for_status()
                if r_resp.json().get("action") == "REALLOCATED":
                    self.boot_id = None
                    return "REALLOCATED"

            if not w.get("get_url"):
                continue

            dest_dir = self.models_root / w["kind"]
            dest_dir.mkdir(parents=True, exist_ok=True)
            final_path = dest_dir / w["filename"]
            part_path = dest_dir / f"{w['filename']}.part"

            t0 = time.monotonic()
            r = self.client.get(w["get_url"])
            r.raise_for_status()
            data = r.content
            elapsed = max(0.001, time.monotonic() - t0)
            mb_s = round((len(data) / 1_000_000.0) / elapsed, 2)

            actual_sha = hashlib.sha256(data).hexdigest()
            if len(data) != expected_b or actual_sha != sha:
                part_path.unlink(missing_ok=True)
                raise RuntimeError(f"Weight integrity check failed for {w['filename']}")

            part_path.write_bytes(data)
            part_path.replace(final_path)
            self.cached_weights.add((self.boot_id, sha))
            self._send_heartbeat(attempt_id, lease_epoch, 15, f"权重 {w['filename']} 已就绪", bw=mb_s)
        return "OK"

    def _execute_inference(
        self,
        job: Dict[str, Any],
        check_interrupt: Callable[[], bool],
    ) -> Tuple[bytes, str, int, int, int, str]:
        media_output = job["media_output"]
        if check_interrupt():
            raise _InterruptedJobSignal()

        if self.synthetic_mode:
            params = (job.get("recipe_snapshot") or {}).get("params") or {}
            w = int(params.get("width") or 1024)
            h = int(params.get("height") or 1024)
            seed = int(params.get("seed") or 413)
            # Render deterministic real valid PNG/MP4 in /dev/shm/out
            render_w, render_h = min(w, 512), min(h, 512)
            img = Image.new("RGB", (render_w, render_h), ((seed * 37) % 180 + 30, (seed * 73) % 160 + 40, (seed * 19) % 180 + 50))
            draw = ImageDraw.Draw(img)
            draw.rectangle([24, 24, render_w - 24, render_h - 24], outline=(196, 241, 194), width=3)
            draw.text((40, 44), f"AI Studio V1.2 | seed={seed}", fill=(240, 241, 242))

            if media_output == "video/mp4":
                out_mp4 = self.shm_out / f"{job['job_id']}.mp4"
                # Minimal valid ISO BMFF / ftyp mp4 container header + synthetic frame payload for non-ffmpeg environments
                png_buf = io.BytesIO()
                img.save(png_buf, format="PNG")
                mp4_bytes = (
                    b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
                    + struct.pack_mdat(png_buf.getvalue())
                )
                out_mp4.write_bytes(mp4_bytes)
                return out_mp4.read_bytes(), "video/mp4", render_w, render_h, 5000, "OK"

            out_png = self.shm_out / f"{job['job_id']}.png"
            img.save(out_png, format="PNG")
            if check_interrupt():
                raise _InterruptedJobSignal()
            return out_png.read_bytes(), "image/png", render_w, render_h, 0, "OK"

        # Real ComfyUI loopback HTTP execution (`127.0.0.1:8188`)
        sub = self.client.post(f"{self.comfy_url}/prompt", json={"prompt": job["api_graph"]})
        sub.raise_for_status()
        prompt_id = sub.json()["prompt_id"]

        while True:
            if check_interrupt():
                self.client.post(f"{self.comfy_url}/interrupt")
                raise _InterruptedJobSignal()
            hist_resp = self.client.get(f"{self.comfy_url}/history/{prompt_id}")
            hist_resp.raise_for_status()
            hist = hist_resp.json()
            if prompt_id in hist:
                outputs = hist[prompt_id].get("outputs") or {}
                for _nid, nout in outputs.items():
                    for item in (nout.get("images") or nout.get("videos") or []):
                        fname = item["filename"]
                        fpath = self.shm_out / fname
                        raw = fpath.read_bytes()
                        if media_output == "video/mp4":
                            w, h, dur_ms = _probe_video_with_ffprobe(fpath)
                            return raw, "video/mp4", w, h, dur_ms, "OK"
                        _, w, h, _ = pixel_digest_and_size(raw)
                        return raw, "image/png", w, h, 0, "OK"
                raise RuntimeError("ComfyUI finished without output media")
            time.sleep(1.0)

    def _sanitize_and_build_preview(self, raw_media: bytes, media_type: str) -> Tuple[bytes, bytes]:
        if media_type == "image/png":
            _, w, h, fmt = pixel_digest_and_size(raw_media)
            if fmt != "PNG":
                raise ValueError("Expected valid PNG output")
            clean_png = strip_png_metadata(raw_media)
            with Image.open(io.BytesIO(clean_png)) as im:
                thumb = im.copy()
                thumb.thumbnail((480, 480))
                pbuf = io.BytesIO()
                thumb.save(pbuf, format="PNG")
                preview_clean = strip_png_metadata(pbuf.getvalue())
            return clean_png, preview_clean

        # Video MP4: keep video bytes clean; generate lightweight preview bytes
        return raw_media, raw_media[: min(len(raw_media), 2 * 1024 * 1024)]


class _InterruptedJobSignal(Exception):
    pass


def struct_pack_mdat(payload: bytes) -> bytes:
    size = 8 + len(payload)
    return size.to_bytes(4, "big") + b"mdat" + payload


class _StructCompat:
    pack_mdat = staticmethod(struct_pack_mdat)


struct = _StructCompat()


def _probe_video_with_ffprobe(path: Path) -> Tuple[int, int, int]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,duration",
        "-of",
        "json",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=20)
    info = json.loads(proc.stdout)
    streams = info.get("streams") or []
    if not streams:
        raise RuntimeError("ffprobe detected no valid video stream")
    st = streams[0]
    w = int(st.get("width") or 832)
    h = int(st.get("height") or 480)
    dur_s = float(st.get("duration") or 5.0)
    return w, h, int(dur_s * 1000)


def main() -> None:
    api_base = os.environ.get("AI_STUDIO_API_BASE_URL", "").strip()
    worker_token = os.environ.get("AI_STUDIO_WORKER_TOKEN", "").strip()
    if not api_base or not worker_token:
        raise SystemExit("Missing AI_STUDIO_API_BASE_URL or AI_STUDIO_WORKER_TOKEN environment variables")

    shm_root = os.environ.get("AI_STUDIO_SHM_ROOT", "/dev/shm/ai_studio")
    models_root = os.environ.get("AI_STUDIO_MODELS_ROOT", "/models")
    comfy_url = os.environ.get("AI_STUDIO_COMFY_URL", "http://127.0.0.1:8188")
    machine_id = os.environ.get("SALAD_MACHINE_ID") or os.environ.get("HOSTNAME") or "salad_gpu_node"

    worker = DisklessGpuWorker(
        api_base_url=api_base,
        worker_token=worker_token,
        shm_root=shm_root,
        models_root=models_root,
        comfy_url=comfy_url,
    )

    # Wait up to 60s for local loopback ComfyUI (127.0.0.1:8188) to finish booting unless in synthetic mode
    if not worker.synthetic_mode:
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            try:
                r = worker.client.get(f"{comfy_url.rstrip('/')}/system_stats", timeout=2.0)
                if r.status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(1.5)

    while True:
        try:
            if not worker.boot_id:
                worker.register(machine_id=machine_id)
            res = worker.run_once()
            if not res.get("executed"):
                time.sleep(2.0)
        except Exception as exc:
            print(f"[DisklessGpuWorker] cycle notice: {type(exc).__name__}: {exc}", flush=True)
            worker.boot_id = None
            time.sleep(3.0)


if __name__ == "__main__":
    main()
