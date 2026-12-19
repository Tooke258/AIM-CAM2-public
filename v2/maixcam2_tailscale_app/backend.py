"""Small Tailscale CLI adapter. No actions are performed by reading status."""
import json
import subprocess
import time
from urllib.parse import urlsplit


def command(args, timeout=8):
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout)


def login_url(output):
    """Read JSON objects emitted by tailscale up without treating logs as a URL."""
    decoder = json.JSONDecoder()
    for i, char in enumerate(output):
        if char != "{":
            continue
        try:
            data, _ = decoder.raw_decode(output[i:])
        except ValueError:
            continue
        if isinstance(data, dict):
            url = data.get("AuthURL")
            if isinstance(url, str):
                parsed = urlsplit(url)
                if parsed.scheme == "https" and parsed.netloc and not parsed.username:
                    return url
    return ""


def status():
    result = command(["tailscale", "status", "--json"])
    # NeedsLogin may have a nonzero exit code and still return valid status JSON.
    try:
        data = json.loads(result.stdout)
    except ValueError:
        raise RuntimeError("Tailscale service unavailable. Tap Connect to start it.") from None
    own = data.get("Self") or {}
    auth = login_url(json.dumps({"AuthURL": data.get("AuthURL")}))
    return dict(state=data.get("BackendState", "Unknown"),
                addresses=data.get("TailscaleIPs") or [],
                online=bool(own.get("Online")), name=own.get("HostName", "CAM2"),
                health=data.get("Health") or [], auth_url=auth,
                sampled=time.monotonic())


def perform(action):
    if action == "disconnect":
        result = command(["tailscale", "down"])
        if result.returncode:
            raise RuntimeError("Disconnect failed; check the device service.")
        return "Disconnected. Your account is still saved.", ""
    if action != "connect":
        raise ValueError("Unknown action")
    service = command(["systemctl", "start", "tailscaled"], timeout=12)
    if service.returncode:
        raise RuntimeError("Cannot start tailscaled. Check the installed service.")
    # Only update these two preferences. Keep account, hostname and other settings.
    prefs = command(["tailscale", "set", "--accept-dns=false", "--accept-routes=false"])
    if prefs.returncode:
        raise RuntimeError("Cannot set local DNS / route preferences.")
    # Up without preference flags reuses saved settings; do not reset them.
    result = command(["tailscale", "up", "--json", "--timeout=12s"], timeout=17)
    url = login_url(result.stdout)
    if url:
        return "Scan with your phone to sign in.", url
    if result.returncode:
        raise RuntimeError("Connection not complete. Check Wi-Fi and try again.")
    return "Connection requested.", ""
