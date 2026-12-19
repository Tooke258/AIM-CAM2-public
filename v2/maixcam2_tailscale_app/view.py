"""OpenCV-rendered touchscreen panel, independent of camera and NPU."""
import textwrap
import cv2
import numpy as np


BG = (17, 25, 37)
FG = (230, 239, 246)
DIM = (152, 175, 194)
GREEN = (103, 224, 169)
BLUE = (114, 197, 240)


def qr_image(url):
    code = cv2.QRCodeEncoder_create().encode(url)
    # Integer scaling and a four-module quiet zone keep the QR readable.
    code = np.pad(code, 4, constant_values=255)
    return code


def buttons(width, height):
    names = ("CONNECT", "DISCONNECT", "REFRESH", "EXIT")
    return [(name, (i*width//4+4, height-57, width//4-8, 49)) for i, name in enumerate(names)]


def hit(x, y, width, height):
    for name, (left, top, w, h) in buttons(width, height):
        if left <= x < left+w and top <= y < top+h:
            return name.lower()
    return None


def render(width, height, info, message="", busy=False, auth_url="", qr=None):
    ui = np.full((height, width, 3), BG, np.uint8)

    def text(s, x, y, color=FG, scale=.55):
        cv2.putText(ui, str(s), (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    text("Tailscale", 18, 32, scale=.85)
    state = info.get("state", "Checking")
    online = state == "Running" and info.get("online")
    label = {"NeedsLogin": "SIGN IN REQUIRED", "NeedsMachineAuth": "ADMIN APPROVAL",
             "Stopped": "DISCONNECTED", "Running": "CONNECTED" if online else "CONNECTING"}.get(state, state.upper())
    text(label, 18, 61, GREEN if online else BLUE, .56)
    for name, (x, y, w, h) in buttons(width, height):
        color = (46, 70, 87) if name == "CONNECT" else (31, 44, 60)
        cv2.rectangle(ui, (x, y), (x+w, y+h), color, -1)
        text(name, x+6, y+30, DIM if busy and name != "EXIT" else FG, .42 if width < 550 else .49)

    text(str(info.get("name", "CAM2"))[:38], 18, 90, DIM, .5)
    addresses = info.get("addresses", [])
    ipv4 = next((v for v in addresses if ":" not in v), "No device IPv4 address")
    text(ipv4, 18, 122, GREEN if online else FG, .66)
    base = 154
    if auth_url and qr is not None and not online:
        available = max(90, min(height-230, width-36))
        scale = max(1, available//qr.shape[0])
        size = qr.shape[0]*scale
        left, top = (width-size)//2, base
        code = cv2.resize(qr, (size, size), interpolation=cv2.INTER_NEAREST)
        if top+size <= height-73:
            ui[top:top+size, left:left+size] = cv2.cvtColor(code, cv2.COLOR_GRAY2RGB)
        text("Scan to log in", 18, height-72, DIM, .48)
    else:
        lines = textwrap.wrap(message or "Tap Connect to join your Tailscale network.", max(24, width//10))
        for i, line in enumerate(lines[:3]):
            text(line, 18, base+i*25, FG, .48)
        warnings = info.get("health", [])
        if warnings and not online:
            warning = textwrap.wrap(str(warnings[0]), max(24, width//11))
            for i, line in enumerate(warning[:2]):
                text(line, 18, base+90+i*22, DIM, .43)
        text("Your Wi-Fi and USB connections stay available.", 18, height-101, DIM, .39)
        text("Connect uses local DNS; ignores subnet routes.", 18, height-80, DIM, .39)
    if busy:
        text("Working...", width-116, 32, BLUE, .48)
    return ui
