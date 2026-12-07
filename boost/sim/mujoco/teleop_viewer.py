"""A MuJoCo viewport with mouse camera controls and BOOST locomotion keys."""

from collections.abc import Callable
import time

import glfw
import mujoco


class TeleopViewer:
    def __init__(
        self, model: mujoco.MjModel, data: mujoco.MjData, *, key_callback: Callable[[int], None]
    ):
        if not glfw.init():
            raise RuntimeError("Could not initialize GLFW for the MuJoCo viewer.")
        self._window = glfw.create_window(1200, 800, "BOOST MuJoCo", None, None)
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

    def sync(self):
        now = time.monotonic()
        if now < self._next_frame:
            return
        self._next_frame = now + 1 / 60
        glfw.poll_events()
        width, height = glfw.get_framebuffer_size(self._window)
        if width and height:
            mujoco.mjv_updateScene(
                self._model, self._data, self._options, None, self._camera,
                mujoco.mjtCatBit.mjCAT_ALL, self._scene,
            )
            mujoco.mjr_render(mujoco.MjrRect(0, 0, width, height), self._scene, self._context)
            glfw.swap_buffers(self._window)

    def close(self):
        self._context.free()
        glfw.destroy_window(self._window)
        glfw.terminate()
