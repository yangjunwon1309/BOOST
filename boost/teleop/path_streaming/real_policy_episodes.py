"""Save independent head and wrist snapshots at accepted PATH episode boundaries."""

from concurrent.futures import ThreadPoolExecutor
import json
import time

import cv2


MAX_FRAME_AGE_NS = 250_000_000


def boundary_frame(frames, name, boundary_ns, now_ns, map_clock):
    best = None
    for frame in frames:
        if frame.bgr is None:
            continue
        try:
            capture_ns, uncertainty_ns = map_clock(name, frame, now_ns)
        except ValueError:
            capture_ns, uncertainty_ns = None, None
        receive_ns = frame.receive_monotonic_ns
        # Arrival before the boundary proves causality even if clock sync is lost.
        if receive_ns <= boundary_ns and (capture_ns is None or capture_ns + uncertainty_ns > boundary_ns):
            stamp, basis = receive_ns, "thor_receive"
        elif capture_ns is not None and capture_ns + uncertainty_ns <= boundary_ns:
            stamp, basis = capture_ns, "thor_capture"
        else:
            continue
        if not 0 <= boundary_ns - stamp <= MAX_FRAME_AGE_NS:
            continue
        rank = (basis == "thor_capture", stamp)
        if best is None or rank > best[0]:
            best = rank, frame, {
                "sequence": frame.sequence, "capture_wall_time_us": frame.capture_wall_time_us,
                "server_capture_ns": frame.capture_monotonic_time_ns, "thor_capture_ns": capture_ns,
                "clock_uncertainty_ns": uncertainty_ns, "thor_receive_ns": receive_ns,
                "boundary_offset_ms": (stamp - boundary_ns) / 1e6, "time_basis": basis,
            }
    return (best[1], best[2]) if best else (None, {"status": "no_recent_frame_before_boundary"})


class PolicyEpisodeRecorder:
    def __init__(self, directory, camera_names, snapshot, map_clock, head_rotation):
        self.directory = directory
        self.camera_names = camera_names
        self.snapshot = snapshot
        self.map_clock = map_clock
        self.head_rotation = head_rotation
        self.started_ns = time.monotonic_ns()
        self.active = None
        self.finished = set()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="episode-images")

    def observe(self, feedback, now_ns):
        last = feedback.get("last_episode_end")
        if last and last["start_ns"] >= self.started_ns and last["session"] not in self.finished:
            # The last completed boundary is repeated by PATH, including after a new g.
            self._begin(last["session"], last["start_ns"], now_ns)
            self._end(last["end_ns"], now_ns, last["end_reason"], last["end_key"])
        if feedback["mode"] == "policy" and feedback.get("episode_start_ns") is not None:
            self._begin(feedback["session"], feedback["episode_start_ns"], now_ns)

    def _begin(self, session, start_ns, now_ns):
        if start_ns < self.started_ns or session in self.finished:
            return
        if self.active:
            if self.active["session"] == session:
                return
            self._end(start_ns, now_ns, "superseded_without_end", None)
        self.active = {"session": session, "start_ns": start_ns}
        self._queue("start", start_ns, now_ns, start_key="g")

    def _end(self, end_ns, now_ns, reason, key):
        if self.active:
            self._queue("end", end_ns, now_ns, end_ns=end_ns, end_key=key, end_reason=reason)
            self.finished.add(self.active["session"])
            self.active = None

    def _queue(self, phase, boundary_ns, now_ns, **fields):
        record = {"type": f"episode_{phase}", "time_ns": boundary_ns, "observed_ns": now_ns,
                  **self.active, **fields}
        frames = [boundary_frame(frames, name, boundary_ns, now_ns, self.map_clock)
                  for name, frames in zip(self.camera_names, self.snapshot(), strict=True)]
        self.worker.submit(self._write, phase, record, frames)

    def _write(self, phase, record, frames):
        session = record["session"]
        record["images"] = {}
        for name, (frame, metadata) in zip(self.camera_names, frames, strict=True):
            if frame is not None:
                rel_path = f"episodes/{session}/{phase}_{name}.jpg"
                path = self.directory / rel_path
                try:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    image = frame.bgr
                    if name == "head_camera" and self.head_rotation == 180:
                        image = cv2.rotate(image, cv2.ROTATE_180)
                    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                        raise OSError(f"could not write {path}")
                    metadata.update(path=rel_path, status="saved")
                except (OSError, cv2.error) as exc:
                    metadata.update(status="write_error", error=str(exc))
            record["images"][name] = metadata
        try:
            with (self.directory / "episodes.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
        except OSError as exc:
            print(f"[EPISODE] log write error: {exc}", flush=True)
            return
        written = sum(item["status"] == "saved" for item in record["images"].values())
        print(f"[EPISODE] {phase} {session[:8]} {written}/{len(frames)} images"
              f"{' (' + record['end_reason'] + ')' if phase == 'end' else ''}", flush=True)

    def close(self):
        now_ns = time.monotonic_ns()
        self._end(now_ns, now_ns, "inference_stopped", None)
        self.worker.shutdown(wait=True)
