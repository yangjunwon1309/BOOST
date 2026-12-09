#!/usr/bin/env python3
"""Calibrate the Thor head camera from live TIM2 pairs with ChArUco or AprilTag."""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import zmq

from calibrate_apriltag_intrinsics import marker_object_points, receive_frame


BOARD_SQUARES = (5, 7)
PRINT_SQUARE_MM = 30.0
MARKER_RATIO = 0.7
EYE_SIZE = (640, 480)
MIN_COMMON_CORNERS = 12
CornerDetector = Callable[[np.ndarray], tuple[np.ndarray | None, np.ndarray | None]]
View = tuple[np.ndarray, np.ndarray, np.ndarray]


def charuco_board(square_mm: float) -> cv2.aruco.CharucoBoard:
    square_m = square_mm / 1000
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    return cv2.aruco.CharucoBoard(BOARD_SQUARES, square_m, square_m * MARKER_RATIO, dictionary)


def print_board(output: Path) -> None:
    from PIL import Image

    pixels_per_mm = 10
    a4_size = (210 * pixels_per_mm, 297 * pixels_per_mm)
    pattern_size = tuple(int(n * PRINT_SQUARE_MM * pixels_per_mm) for n in BOARD_SQUARES)
    pattern = charuco_board(PRINT_SQUARE_MM).generateImage(pattern_size, marginSize=0)
    page = Image.new("L", a4_size, color=255)
    page.paste(Image.fromarray(pattern), tuple((a - b) // 2 for a, b in zip(a4_size, pattern_size)))
    output.parent.mkdir(parents=True, exist_ok=True)
    page.save(output, format="PDF", resolution=25.4 * pixels_per_mm)
    print(f"Saved {output}. Print on A4 at actual size (100%).")
    print("Measure several square widths on the paper and divide by the number of squares.")


def head_frame(socket: zmq.Socket, timeout: float) -> np.ndarray:
    width, height, image = receive_frame(socket, timeout)
    if (width, height) != (2 * EYE_SIZE[0], EYE_SIZE[1]):
        raise ValueError(f"Expected a 1280x480 side-by-side frame, got {width}x{height}")
    return image


def apriltag_corners(tag_id: int) -> CornerDetector:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, parameters)
    corner_ids = np.arange(4, dtype=np.int32)

    def detect(image: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
        for scale in (1, 2):
            view = image if scale == 1 else cv2.resize(image, None, fx=scale, fy=scale)
            markers, ids, _ = detector.detectMarkers(view)
            if ids is None:
                continue
            matches = np.flatnonzero(ids.ravel() == tag_id)
            if len(matches) == 1:
                corners = (markers[matches[0]].reshape(4, 1, 2) + 0.5) / scale - 0.5
                edges = corners - np.roll(corners, 1, axis=0)
                if np.linalg.norm(edges, axis=2).min() >= 16:
                    return corners, corner_ids
        return None, None

    return detect


def capture(
    args: argparse.Namespace, detect: CornerDetector, target: str, min_corners: int
) -> list[View]:
    views: list[View] = []
    endpoint = f"tcp://{args.host}:{args.port}"
    with zmq.Context() as context, context.socket(zmq.SUB) as socket:
        socket.linger = 0
        socket.setsockopt(zmq.SUBSCRIBE, b"")
        socket.setsockopt(zmq.CONFLATE, 1)
        socket.connect(endpoint)
        head_frame(socket, args.timeout)
        print(f"Connected to {endpoint} (1280x480, left eye then right eye).")
        print(f"Hold the {target} still in both eyes. Enter captures, q calibrates, Ctrl-C cancels.")
        print("Vary distance, tilt and position. Cover the middle and all sides in both eyes.")
        while True:
            command = input(f"Accepted stereo pairs {len(views)}/{args.min_views} > ").strip().lower()
            if command == "q":
                if len(views) >= args.min_views:
                    return views
                print(f"Collect at least {args.min_views} pairs before calibrating.")
                continue
            if command:
                continue
            try:
                image = head_frame(socket, args.timeout)
            except TimeoutError as error:
                print(error)
                continue
            middle = EYE_SIZE[0]
            left, left_ids = detect(np.ascontiguousarray(image[:, :middle]))
            right, right_ids = detect(np.ascontiguousarray(image[:, middle:]))
            if left_ids is None or right_ids is None:
                print(f"{target} missing or too small in at least one eye. Reposition it and retry.")
                continue
            common, li, ri = np.intersect1d(left_ids, right_ids, return_indices=True)
            if common.size < min_corners:
                print(f"Only {common.size} shared corners. Need {min_corners} in both eyes.")
                continue
            left, right = left[li], right[ri]
            for previous_ids, previous_left, previous_right in views:
                shared, now, previous = np.intersect1d(common, previous_ids, return_indices=True)
                if shared.size < min_corners:
                    continue
                left_shift = np.linalg.norm(left[now] - previous_left[previous], axis=2).mean()
                right_shift = np.linalg.norm(right[now] - previous_right[previous], axis=2).mean()
                if max(left_shift, right_shift) < 5:
                    print("Target position is too close to an earlier capture. Move or tilt it.")
                    break
            else:
                views.append((common, left, right))
                print(f"Captured {common.size} shared corners.")


def solve(points: np.ndarray, views: list[View], *, tag_size_m: float | None = None) -> dict:
    # Keep every fifth capture outside the fit to check rectification on unseen poses.
    train = [view for i, view in enumerate(views, start=1) if i % 5]
    held_out = [view for i, view in enumerate(views, start=1) if i % 5 == 0]
    ids, left, right = zip(*train)
    object_points = [points[corners] for corners in ids]
    # Omit the highest radial term with a sparse four-corner target.
    flags = cv2.CALIB_FIX_K3 if tag_size_m is not None else 0
    rms_l, k_l, d_l, _, _ = cv2.calibrateCamera(object_points, left, EYE_SIZE, None, None, flags=flags)
    rms_r, k_r, d_r, _, _ = cv2.calibrateCamera(object_points, right, EYE_SIZE, None, None, flags=flags)
    rms_stereo, k_l, d_l, k_r, d_r, rotation, translation, _, _ = cv2.stereoCalibrate(
        object_points, left, right, k_l, d_l, k_r, d_r, EYE_SIZE, flags=cv2.CALIB_FIX_INTRINSIC
    )
    r1, r2, p1, p2, q, roi1, roi2 = cv2.stereoRectify(
        k_l, d_l, k_r, d_r, EYE_SIZE, rotation, translation, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0
    )
    calibration = dict(
        K_left=k_l, D_left=d_l, K_right=k_r, D_right=d_r,
        left_to_right_R=rotation, left_to_right_t=translation.ravel(),
        R1=r1, R2=r2, P1=p1, P2=p2, Q=q, roi1=roi1, roi2=roi2, image_size=EYE_SIZE,
    )
    if not all(np.isfinite(value).all() for value in calibration.values()):
        raise ValueError("Non-finite calibration result. Capture more varied target poses.")
    if p2[0, 3] >= 0:
        raise ValueError("Expected horizontal stereo with positive left-minus-right disparity. Check eye order.")

    vertical_errors = []
    edge_errors_mm = []
    for _, points_l, points_r in held_out:
        lr = cv2.undistortPoints(points_l, k_l, d_l, R=r1, P=p1).reshape(-1, 2)
        rr = cv2.undistortPoints(points_r, k_r, d_r, R=r2, P=p2).reshape(-1, 2)
        vertical_errors.extend(np.abs(lr[:, 1] - rr[:, 1]))
        if tag_size_m is not None:
            homogeneous = cv2.triangulatePoints(p1, p2, lr.T, rr.T).T
            if np.any(np.abs(homogeneous[:, 3]) < 1e-7):
                raise ValueError("Held-out tag could not be triangulated. Capture more varied poses.")
            xyz = homogeneous[:, :3] / homogeneous[:, 3:]
            if not np.isfinite(xyz).all() or np.any(xyz[:, 2] <= 0):
                raise ValueError("Held-out tag has invalid depth. Check eye order and capture again.")
            edges = np.linalg.norm(xyz - np.roll(xyz, 1, axis=0), axis=1)
            edge_errors_mm.extend(1000 * np.abs(edges - tag_size_m))
    median, p90 = np.percentile(vertical_errors, [50, 90])
    if edge_errors_mm:
        calibration["held_out_tag_edge_median_error_mm"] = np.median(edge_errors_mm)
    return dict(
        **calibration,
        baseline_m=np.linalg.norm(translation),
        rms_left_px=rms_l,
        rms_right_px=rms_r,
        rms_stereo_px=rms_stereo,
        held_out_vertical_median_px=median,
        held_out_vertical_p90_px=p90,
        fit_views=len(train),
        held_out_views=len(held_out),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    board_command = commands.add_parser("board", help="Create an A4 printable PDF")
    board_command.add_argument("--output", type=Path, required=True)
    calibrate = commands.add_parser("calibrate", help="Calibrate from live stereo pairs")
    calibrate.add_argument("--output", type=Path, required=True, help="Output NumPy .npz archive")
    calibrate.add_argument("--target", choices=("charuco", "apriltag"), default="charuco")
    calibrate.add_argument("--tag-id", type=int, default=1, help="AprilTag 36h11 ID (default: parcel tag 1)")
    calibrate.add_argument("--square-mm", type=float, required=True, help="ChArUco square or black tag edge in mm")
    calibrate.add_argument(
        "--square-height-mm", type=float, help="Measured ChArUco square height when it differs from its width"
    )
    calibrate.add_argument("--host", default="127.0.0.1")
    calibrate.add_argument("--port", type=int, default=55558)
    calibrate.add_argument(
        "--stream-rotation-deg", type=int, choices=(0, 180),
        help="Record the Teleimager head-frame rotation used for capture",
    )
    calibrate.add_argument("--min-views", type=int, default=30)
    calibrate.add_argument("--timeout", type=float, default=5)
    args = parser.parse_args()
    try:
        if args.command == "board":
            if args.output.suffix.lower() != ".pdf":
                raise ValueError("Board output must use the .pdf extension")
            print_board(args.output)
            return 0
        if args.output.suffix != ".npz":
            raise ValueError("Calibration output must use the .npz extension")
        if not math.isfinite(args.square_mm) or args.square_mm <= 0:
            raise ValueError("--square-mm must be positive and finite")
        square_height_mm = args.square_mm
        if args.square_height_mm is not None:
            if args.target != "charuco":
                raise ValueError("--square-height-mm is only available for ChArUco")
            square_height_mm = args.square_height_mm
            if not math.isfinite(square_height_mm) or square_height_mm <= 0:
                raise ValueError("--square-height-mm must be positive and finite")
        if args.min_views < 20:
            raise ValueError("--min-views must be at least 20")
        if args.output.exists():
            raise FileExistsError(f"{args.output} already exists. Choose another output path.")
        if args.target == "apriltag":
            if not 0 <= args.tag_id < 587:
                raise ValueError("--tag-id must be between 0 and 586 for AprilTag 36h11")
            tag_size_m = args.square_mm / 1000
            views = capture(args, apriltag_corners(args.tag_id), f"AprilTag {args.tag_id}", 4)
            result = solve(marker_object_points(tag_size_m), views, tag_size_m=tag_size_m)
            target_info = dict(target="apriltag", tag_id=args.tag_id, tag_family="tag36h11")
            print(f"Held-out tag edge median error: {result['held_out_tag_edge_median_error_mm']:.1f} mm")
        else:
            board = charuco_board(args.square_mm)
            detector = cv2.aruco.CharucoDetector(board)

            def detect_board(image: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
                corners, ids, _, _ = detector.detectBoard(image)
                if ids is not None and board.checkCharucoCornersCollinear(ids):
                    return None, None
                return corners, ids

            views = capture(args, detect_board, "ChArUco board", MIN_COMMON_CORNERS)
            points = board.getChessboardCorners().copy()
            points[:, 1] *= square_height_mm / args.square_mm
            result = solve(points, views)
            target_info = dict(target="charuco", board_squares=BOARD_SQUARES, square_height_mm=square_height_mm)
        print(f"Fit pairs: {result['fit_views']}. Held-out pairs: {result['held_out_views']}.")
        print(f"RMS left/right/stereo: {result['rms_left_px']:.3f} / "
              f"{result['rms_right_px']:.3f} / {result['rms_stereo_px']:.3f} px")
        print(f"Held-out vertical disparity median/P90: {result['held_out_vertical_median_px']:.3f} / "
              f"{result['held_out_vertical_p90_px']:.3f} px")
        print(f"Estimated baseline: {result['baseline_m'] * 1000:.2f} mm")
        if args.stream_rotation_deg is not None:
            target_info["stream_rotation_deg"] = args.stream_rotation_deg
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as output:
            np.savez(output, **result, **target_info, square_mm=args.square_mm)
        print(f"Saved {args.output}")
    except KeyboardInterrupt:
        return 130
    except (OSError, EOFError, ValueError, zmq.ZMQError, cv2.error) as error:
        print(f"Head stereo calibration failed: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
