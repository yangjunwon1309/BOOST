"""Collect diagnostic camera pairs after the grasp decision and plan publication."""

import cv2


HELD_OFFSET_NS = 1_000_000_000


class GraspGuardCapture:
    def __init__(self, directory, read_view, log):
        self.directory = directory
        self.read_view = read_view
        self.log = log
        self.pending = []

    def add(self, session, event):
        self.pending.append({"session": session, **event, "guard_frames": {}, "guard_frame_ns": {}})

    def _save(self, event, kind, pair):
        stamp, frames = pair
        prefix = f"s{event['session'][:8]}_d{event['decision_index']}_{kind}"
        paths = {}
        event["guard_frame_ns"][kind] = stamp
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            for name, frame in zip(("head", "wrist"), frames, strict=True):
                path = self.directory / f"{prefix}_{name}.jpg"
                if not cv2.imwrite(str(path), frame.bgr, [cv2.IMWRITE_JPEG_QUALITY, 90]):
                    raise OSError(f"could not write {path}")
                paths[name] = str(path)
        except (OSError, cv2.error) as exc:
            message = " ".join(str(exc).split())
            print(f"[GUARD] frame save warning for {prefix}: {message}", flush=True)
        event["guard_frames"][kind] = paths

    def _finish(self, event):
        self.log(event)
        view = event["view"]
        distance = view["hold"]["d_min"] if view is not None else None
        view_text = f"d={distance:.3f}" if distance is not None else "unavailable"
        limit = event["retry_limit"]
        print(f"[GUARD] CLOSE→{event['state']} {event['classification']} q_s={event['q_s']:.3f} "
              f"(retry {event['retries_used']}/{limit if limit is not None else 'unlimited'}) "
              f"| view {view_text} (diagnostic)", flush=True)

    def update(self, history, *, flush=False):
        if not self.pending:
            return
        pairs = sorted(((obs - round(max(ages) * 1e6), frames)
                        for obs, _, _, _, frames, ages, _, _ in history
                        if len(frames) == 2 and all(frame.bgr is not None for frame in frames)),
                       key=lambda pair: pair[0])
        waiting = []
        for event in self.pending:
            settle_ns = event["settle_ns"]
            saved = event["guard_frames"]
            if "classify" not in saved:
                pair = next((pair for pair in pairs if event["view_floor_ns"] <= pair[0]), None)
                if pair is not None:
                    self._save(event, "classify", pair)
                    try:
                        event["view"] = self.read_view(pair[1], event["q_s"], pair[0])
                    except Exception as exc:
                        print(f"[GUARD] view warning for d{event['decision_index']}: {exc}", flush=True)
                elif flush:
                    saved["classify"] = {}
            if event["held"] and "held1s" not in saved:
                target = settle_ns + HELD_OFFSET_NS
                candidates = [pair for pair in pairs if pair[0] >= settle_ns]
                best = event.pop("held_candidate", None)
                if best is not None:
                    candidates.append(best)
                best = min(candidates, key=lambda pair: abs(pair[0] - target), default=None)
                if flush or any(pair[0] >= target for pair in candidates):
                    if best is not None:
                        self._save(event, "held1s", best)
                    else:
                        saved["held1s"] = {}
                elif best is not None:
                    event["held_candidate"] = best
            if "classify" in saved and (not event["held"] or "held1s" in saved):
                self._finish(event)
            else:
                waiting.append(event)
        self.pending = waiting
