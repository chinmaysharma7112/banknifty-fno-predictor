"""Daily Zerodha Kite login — generates access token for .env"""

from __future__ import annotations

import os
import sys
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
REDIRECT_URL = "http://127.0.0.1:8765/"


def _load_env() -> dict[str, str]:
    vals: dict[str, str] = {}
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            vals[k.strip()] = v.strip()
    return vals


def _save_env(vals: dict[str, str]) -> None:
    lines = [
        "# Kite Connect credentials — do not commit",
        f"KITE_API_KEY={vals.get('KITE_API_KEY', '')}",
        f"KITE_API_SECRET={vals.get('KITE_API_SECRET', '')}",
        f"KITE_ACCESS_TOKEN={vals.get('KITE_ACCESS_TOKEN', '')}",
        f"KITE_CLIENT_ID={vals.get('KITE_CLIENT_ID', '')}",
        "",
    ]
    ENV_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved -> {ENV_PATH}")


def main() -> None:
    vals = _load_env()
    api_key = vals.get("KITE_API_KEY") or input("KITE_API_KEY: ").strip()
    api_secret = vals.get("KITE_API_SECRET") or input("KITE_API_SECRET: ").strip()

    if not api_key or not api_secret:
        print("Error: set KITE_API_KEY and KITE_API_SECRET in .env first")
        print("Create app at https://developers.kite.trade/apps")
        sys.exit(1)

    vals["KITE_API_KEY"] = api_key
    vals["KITE_API_SECRET"] = api_secret
    _save_env(vals)

    login_url = (
        f"https://kite.zerodha.com/connect/login?api_key={api_key}"
        f"&v=3"
    )
    print("\n1. Opening Kite login in browser...")
    print(f"   If it does not open, visit:\n   {login_url}\n")
    print(f"2. After login you are redirected to your app redirect URL")
    print(f"   Use this redirect URL in your app settings: {REDIRECT_URL}")
    print("3. Copy the request_token from the redirect URL")
    print("   Example: http://127.0.0.1:8765/?request_token=XXXX&action=login&status=success\n")
    webbrowser.open(login_url)

    request_token = input("Paste request_token here: ").strip()
    if not request_token:
        print("No token entered.")
        sys.exit(1)

    from kiteconnect import KiteConnect

    kite = KiteConnect(api_key=api_key)
    data = kite.generate_session(request_token, api_secret=api_secret)
    access_token = data["access_token"]

    vals["KITE_ACCESS_TOKEN"] = access_token
    _save_env(vals)

    print("\nLogin OK. Access token saved for today.")
    print("Test: python scripts/kite_test.py")


if __name__ == "__main__":
    main()
