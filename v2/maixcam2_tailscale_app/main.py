"""CAM2 launcher app for Tailscale. Importing this file never changes networking."""
import argparse
import json
from queue import Empty, Queue
import sys
import threading
import time

from backend import perform, status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true", help="Read-only service check, no screen")
    args = parser.parse_args([x for x in sys.argv[1:] if x.strip()])
    if args.probe:
        s = status()
        # Never write sign-in URLs or peer identities to logs.
        print(json.dumps({k: s[k] for k in ("state", "online", "addresses", "name")}))
        from view import qr_image
        assert qr_image("https://example.com/test").ndim == 2
        print("PROBE_OK: status and QR encoder")
        return

    from maix import app, display, image, touchscreen
    from view import hit, qr_image, render

    disp = display.Display()
    touch = touchscreen.TouchScreen()
    actions, events = Queue(maxsize=1), Queue()
    stop = threading.Event()

    def worker():
        last_poll = 0
        while not stop.is_set():
            action = None
            try:
                action = actions.get(timeout=.2)
                if action != "refresh":
                    message, url = perform(action)
                    events.put(("action", (message, url)))
            except Empty:
                pass
            except Exception:
                events.put(("error", "Request failed. Check Wi-Fi or the Tailscale service."))
            if action or time.monotonic()-last_poll >= 2:
                try:
                    events.put(("status", status()))
                except Exception as e:
                    events.put(("error", str(e)))
                last_poll = time.monotonic()
            if action:
                events.put(("idle", None))

    threading.Thread(target=worker, daemon=True).start()
    info = dict(state="Checking", addresses=[], name="CAM2", health=[], online=False)
    message, auth, qr = "Checking Tailscale...", "", None
    busy, down, dirty = False, False, True
    last_draw = 0
    try:
        while not app.need_exit():
            try:
                while True:
                    kind, payload = events.get_nowait()
                    dirty = True
                    if kind == "status":
                        info = payload
                        new_auth = payload.get("auth_url")
                        if new_auth and new_auth != auth:
                            auth, qr = new_auth, qr_image(new_auth)
                        if info.get("online") and info["state"] == "Running":
                            auth, qr, message = "", None, "Ready for SSH and file transfer."
                        if info["state"] == "Stopped":
                            auth, qr = "", None
                    elif kind == "action":
                        message, new_auth = payload
                        if new_auth:
                            auth, qr = new_auth, qr_image(new_auth)
                        else:
                            auth, qr = "", None
                    elif kind == "error":
                        message = payload
                    elif kind == "idle":
                        busy = False
            except Empty:
                pass
            x, y, pressed = touch.read()
            if pressed and not down:
                action = hit(x, y, disp.width(), disp.height())
                if action == "exit":
                    break
                if action and not busy:
                    busy, dirty = True, True
                    message = "Connecting..." if action == "connect" else "Updating..."
                    actions.put_nowait(action)
            down = pressed
            now = time.monotonic()
            if dirty and now-last_draw > .15:
                ui = render(disp.width(), disp.height(), info, message, busy, auth, qr)
                disp.show(image.from_bytes(disp.width(), disp.height(), image.Format.FMT_RGB888, ui.tobytes()))
                dirty, last_draw = False, now
            time.sleep(.02)
    finally:
        # Exiting the panel keeps an established VPN running.
        stop.set()


if __name__ == "__main__":
    main()
