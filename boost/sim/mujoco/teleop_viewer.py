"""A MuJoCo viewport with mouse camera controls and BOOST locomotion keys."""

from collections.abc import Callable
import time

import glfw
import mujoco
import numpy as np


PREVIEW_CAMERAS = (
    ("head_camera_left", "Head L"),
    ("head_camera_right", "Head R"),
    ("left_wrist_camera", "Wrist L"),
    ("right_wrist_camera", "Wrist R"),
)


class TeleopViewer:
    def __init__(
        self, model: mujoco.MjModel, data: mujoco.MjData, *,
        key_callback: Callable[[int], None], camera_preview: bool = False,
        overlay_provider: Callable[[], tuple[str, str, list[dict]]] | None = None,
    ):
        self._overlay_provider = overlay_provider
        self._overlay_next = 0.0
        self._overlay_data = ("", "", [])
        self._previews = []
        if camera_preview:
            for name, label in PREVIEW_CAMERAS:
                camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
                if camera_id < 0:
                    continue
                camera = mujoco.MjvCamera()
                camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
                camera.fixedcamid = camera_id
                width, height = model.cam_resolution[camera_id]
                aspect = width / height if width > 0 and height > 0 else 4 / 3
                self._previews.append((camera, label, aspect))
            if not self._previews:
                raise ValueError("This scene has no head or wrist cameras for --camera-preview.")

        if not glfw.init():
            raise RuntimeError("Could not initialize GLFW for the MuJoCo viewer.")
        width, height = (1440, 900) if self._previews else (1200, 800)
        self._window = glfw.create_window(width, height, "BOOST MuJoCo", None, None)
        if not self._window:
            glfw.terminate()
            raise RuntimeError("Could not open the MuJoCo viewer window.")

        self._model = model
        self._data = data
        self._camera = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(model, self._camera)
        self._options = mujoco.MjvOption()
        self._scene = mujoco.MjvScene(model, maxgeom=10000)
        self._last_cursor = glfw.get_cursor_pos(self._window)
        self._next_frame = 0.0
        glfw.set_cursor_pos_callback(self._window, self._move_camera)
        glfw.set_scroll_callback(self._window, self._zoom)

        def on_key(_window, key, _scancode, action, mods):
            if action == glfw.PRESS and not mods & (glfw.MOD_CONTROL | glfw.MOD_ALT | glfw.MOD_SUPER):
                key_callback(key)

        glfw.set_key_callback(self._window, on_key)
        glfw.make_context_current(self._window)
        # Keep viewer refresh independent of the 500 Hz physics loop.
        glfw.swap_interval(0)
        self._context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100)

    def _move_camera(self, window, x, y):
        old_x, old_y = self._last_cursor
        self._last_cursor = x, y
        if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
            action = mujoco.mjtMouse.mjMOUSE_ROTATE_V
        elif glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS:
            action = mujoco.mjtMouse.mjMOUSE_MOVE_V
        else:
            return
        height = max(glfw.get_window_size(window)[1], 1)
        mujoco.mjv_moveCamera(
            self._model, action, (x - old_x) / height, (y - old_y) / height,
            self._camera,
        )

    def _zoom(self, _window, _xoffset, yoffset):
        mujoco.mjv_moveCamera(
            self._model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0.0, -0.05 * yoffset,
            self._camera,
        )

    def is_running(self):
        return not glfw.window_should_close(self._window)

    def _append_overlay_markers(self):
        left_text, right_text, markers = self._overlay_data
        capacity = len(self._scene.geoms)
        if self._scene.ngeom + len(markers) > capacity:
            raise RuntimeError(
                f"viewer scene has room for {capacity - self._scene.ngeom} markers, "
                f"but overlay requested {len(markers)}"
            )
        identity = np.eye(3, dtype=np.float64).reshape(-1)
        for marker in markers:
            position = np.asarray(marker["pos"], dtype=np.float64)
            rgba = np.asarray(marker["rgba"], dtype=np.float32)
            radius = float(marker["radius"])
            if (position.shape != (3,) or rgba.shape != (4,) or not np.isfinite(radius)
                    or radius <= 0.0 or not np.all(np.isfinite(position))
                    or not np.all(np.isfinite(rgba))):
                raise ValueError(f"invalid viewer overlay marker: {marker}")
            geom = self._scene.geoms[self._scene.ngeom]
            mujoco.mjv_initGeom(
                geom, mujoco.mjtGeom.mjGEOM_SPHERE,
                np.asarray([radius, 0.0, 0.0], dtype=np.float64),
                position, identity, rgba,
            )
            self._scene.ngeom += 1

    def _render(self, camera, viewport, *, main_view: bool = False):
        mujoco.mjv_updateScene(
            self._model, self._data, self._options, None, camera,
            mujoco.mjtCatBit.mjCAT_ALL, self._scene,
        )
        if main_view and self._overlay_provider is not None:
            now = time.monotonic()
            if now >= self._overlay_next:
                self._overlay_data = self._overlay_provider()
                if (not isinstance(self._overlay_data, tuple) or len(self._overlay_data) != 3
                        or not isinstance(self._overlay_data[0], str)
                        or not isinstance(self._overlay_data[1], str)
                        or not isinstance(self._overlay_data[2], list)):
                    raise TypeError("overlay_provider must return (left_text, right_text, markers)")
                self._overlay_next = now + 1.0 / 30.0
            self._append_overlay_markers()
        mujoco.mjr_render(viewport, self._scene, self._context)
        if main_view and self._overlay_provider is not None:
            left_text, right_text, _ = self._overlay_data
            mujoco.mjr_overlay(
                mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                viewport, left_text, right_text, self._context,
            )

    def _render_previews(self, width, height):
        gap = 4
        mujoco.mjr_rectangle(mujoco.MjrRect(0, 0, width, height), .08, .08, .08, 1.)
        for index, (camera, label, aspect) in enumerate(self._previews):
            left = width * index // len(self._previews)
            cell_width = width * (index + 1) // len(self._previews) - left
            image_width = min(cell_width - 2 * gap, int((height - 2 * gap) * aspect))
            image_height = int(image_width / aspect)
            if image_width <= 0 or image_height <= 0:
                continue
            viewport = mujoco.MjrRect(
                left + (cell_width - image_width) // 2, (height - image_height) // 2,
                image_width, image_height,
            )
            self._render(camera, viewport)
            mujoco.mjr_overlay(
                mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                viewport, label, "", self._context,
            )

    def sync(self):
        now = time.monotonic()
        if now < self._next_frame:
            return
        self._next_frame = now + 1 / (30 if self._previews else 60)
        glfw.poll_events()
        width, height = glfw.get_framebuffer_size(self._window)
        if width and height:
            preview_height = 0
            if self._previews:
                camera_aspect = min(aspect for _, _, aspect in self._previews)
                preview_height = min(int(width / len(self._previews) / camera_aspect), height * 2 // 5)
            if preview_height:
                self._render_previews(width, preview_height)
            self._render(
                self._camera, mujoco.MjrRect(0, preview_height, width, height - preview_height),
                main_view=True,
            )
            glfw.swap_buffers(self._window)

    def close(self):
        self._context.free()
        glfw.destroy_window(self._window)
        glfw.terminate()
