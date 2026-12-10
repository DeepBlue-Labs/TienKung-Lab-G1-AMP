"""Keyboard-driven command term for graphical v7 playback."""

from g1_guard_commands import fixed_v7_command


class KeyboardVelocityCommand:
    AXES = (("W", "S"), ("A", "D"), ("Q", "E"))
    MOTION_KEYS = frozenset("WSADQE")
    BOUND_KEYS = MOTION_KEYS | {"Z", "X", "SPACE"}

    def __init__(self, template, settings):
        import carb.input
        import omni.appwindow

        window = omni.appwindow.get_default_app_window()
        if window is None or window.get_keyboard() is None:
            raise RuntimeError("--keyboard requires an Isaac Sim window on a graphical desktop")
        self._events = carb.input.KeyboardEventType
        self._input = carb.input.acquire_input_interface()
        self._keyboard = window.get_keyboard()
        self.command = template.new_zeros(template.shape)
        self._settings = settings
        self._pressed = set()
        self._gear = 2
        self._last = (0.0, 0.0, 0.0)
        self._focus_subscription = window.get_window_focus_event_stream().create_subscription_to_pop(
            self._focus_changed, name="G1 keyboard command focus")
        self._subscription = self._input.subscribe_to_keyboard_events(self._keyboard, self._key_event)
        print("[KEYBOARD] W/S forward/back, A/D left/right, Q/E yaw left/right, "
              "Z/X slower/faster, Space stop. Speed level 2/4.", flush=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._input.unsubscribe_from_keyboard_events(self._keyboard, self._subscription)
        self._focus_subscription = None

    def _focus_changed(self, event):
        self._pressed.clear()

    def _key_event(self, event, *args):
        key = event.input.name
        if key not in self.BOUND_KEYS:
            return True
        if event.type == self._events.KEY_PRESS:
            if key in self.MOTION_KEYS:
                self._pressed.add(key)
            elif key == "SPACE":
                self._pressed.clear()
            else:
                self._gear = max(1, min(4, self._gear + (1 if key == "X" else -1)))
                print(f"[KEYBOARD] Speed level {self._gear}/4", flush=True)
        elif event.type == self._events.KEY_RELEASE:
            self._pressed.discard(key)
        return False

    def compute(self, dt):
        values = []
        for (positive, negative), (lo, hi) in zip(self.AXES, self._settings["ranges"]):
            direction = int(positive in self._pressed) - int(negative in self._pressed)
            values.append((hi if direction > 0 else lo if direction < 0 else 0.0) * (self._gear / 4))
        current = fixed_v7_command(values, self._settings)
        if current != self._last:
            self.command[:] = self.command.new_tensor(current)
            self._last = current
            print(f"[KEYBOARD] vx={current[0]:+.3f} m/s  vy={current[1]:+.3f} m/s  "
                  f"yaw={current[2]:+.3f} rad/s", flush=True)

    def reset(self, env_ids=None):
        # Keep the live keyboard command across simulator episode resets.
        return {}
