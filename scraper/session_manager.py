"""
scraper/session_manager.py
Handles creating and reusing a logged-in Quotex browser session.

STRATEGY: Persistent Chrome profile stored in data/chrome_profile/
- Copies your real Chrome profile on first run (best anti-detection)
- Falls back to a fresh profile if real profile not found
- Saves everything: cookies, localStorage, fingerprints, etc.

Commands:
  python scraper/session_manager.py            # setup / first-time login
  python scraper/session_manager.py --test     # verify session is valid
  python scraper/session_manager.py --reset    # wipe & start over
"""

import os, sys, shutil, time, argparse, threading

from patchright.sync_api import sync_playwright

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import config

# ── Paths ──────────────────────────────────────────────────────────────────────
PROFILE_DIR = os.path.join(config.DATA_DIR, "chrome_profile")

REAL_CHROME_PROFILE = os.path.expandvars(
    r"%LOCALAPPDATA%\Google\Chrome\User Data"
)

# ── URL patterns that mean "we are logged in" ──────────────────────────────────
LOGGED_IN_PATTERNS = [
    "/trade",        # /en/trade, /en/demo-trade, /trade, /demo-trade
    "/cabinet",
    "dashboard",
    "demo-trade",    # explicit match for demo account
]


def _is_logged_in(page) -> bool:
    url = page.url.lower()
    # Also check we're NOT on a sign-in / login page
    if "sign-in" in url or "login" in url or "signin" in url:
        return False
    return any(pat in url for pat in LOGGED_IN_PATTERNS)


# ── Chrome helpers ─────────────────────────────────────────────────────────────

def _find_chrome_exe() -> str:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    return ""


def _copy_real_profile():
    """Copy real Chrome profile to PROFILE_DIR (done once)."""
    if not os.path.isdir(REAL_CHROME_PROFILE):
        print(f"[session] Real Chrome profile not found — using fresh profile.")
        os.makedirs(PROFILE_DIR, exist_ok=True)
        return

    print(f"[session] Copying real Chrome profile (one-time, ~10-30 sec)…")
    SKIP_DIRS  = {"crashpad", "crash reports", "gpucache", "code cache", "shader_cache"}
    SKIP_FILES = {"lockfile", "singletonlock", "singleton_cookie", "singleton_socket"}

    os.makedirs(PROFILE_DIR, exist_ok=True)
    for item in os.listdir(REAL_CHROME_PROFILE):
        if item.lower() in SKIP_DIRS | SKIP_FILES:
            continue
        src = os.path.join(REAL_CHROME_PROFILE, item)
        dst = os.path.join(PROFILE_DIR, item)
        try:
            if os.path.isdir(src):
                shutil.copytree(src, dst, dirs_exist_ok=True,
                                ignore=shutil.ignore_patterns("*.lock", "lockfile"))
            else:
                shutil.copy2(src, dst)
        except Exception:
            pass
    print("[session] Profile copy done.")


def _launch(playwright, headless: bool):
    """Launch a persistent context — real Chrome binary, no bot flags."""
    exe = _find_chrome_exe()
    return playwright.chromium.launch_persistent_context(
        user_data_dir   = PROFILE_DIR,
        headless        = headless,
        executable_path = exe if exe else None,
        args = [
            "--disable-blink-features=AutomationControlled",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-infobars",
        ],
        ignore_default_args = [
            "--enable-automation",   # removes "Chrome is automated" bar
            "--no-sandbox",          # was causing blank-page bot detection
        ],
        viewport    = {"width": 1280, "height": 800},
        locale      = "en-US",
        timezone_id = "Asia/Karachi",
    )


# ── Public API ─────────────────────────────────────────────────────────────────

def profile_exists() -> bool:
    return os.path.isdir(PROFILE_DIR) and bool(os.listdir(PROFILE_DIR))


def create_session_if_missing() -> bool:
    """
    Opens a visible browser for one-time manual login.
    Profile is saved automatically when the context closes.
    """
    if not profile_exists():
        _copy_real_profile()

    print(f"\n[session] Launching browser…")
    print(f"[session] URL: {config.QUOTEX_URL}\n")

    with sync_playwright() as p:
        ctx  = _launch(p, headless=False)
        page = ctx.pages[0] if ctx.pages else ctx.new_page()

        page.goto(config.QUOTEX_URL, wait_until="domcontentloaded", timeout=40_000)
        page.wait_for_timeout(3_000)

        if _is_logged_in(page):
            print("[session] ✅  Already logged in!")
        else:
            print("[session] Please log in manually in the browser window.")
            print("─" * 58)
            print("  1. Enter your email + password and click Sign In")
            print("  2. Solve any captcha / 2FA if shown")
            print("  3. Wait until you see the EUR/USD trading chart")
            print("  4. Come back here and press ENTER")
            print("─" * 58)

            # Background thread polls for login
            stop_poll = threading.Event()
            def _poll():
                while not stop_poll.is_set():
                    time.sleep(1)
                    try:
                        if _is_logged_in(page):
                            print("\n[session] ✅  Login detected automatically!")
                            stop_poll.set()
                    except Exception:
                        pass
            threading.Thread(target=_poll, daemon=True).start()

            input("\nPress ENTER once you see the trading chart…\n")
            stop_poll.set()

        # Close flushes the entire profile to disk
        ctx.close()

    print(f"[session] ✅  Session saved to: {PROFILE_DIR}")
    return True


def load_browser_with_session(playwright, headless=None):
    """
    Load saved session for use by the trading bot.

    Returns (None, context, page).
      - browser is None  →  use context.close() to shut down
      - page is NOT navigated yet  →  register WS handlers first, then goto()

    Raises FileNotFoundError if no session exists.
    """
    if not profile_exists():
        raise FileNotFoundError(
            f"No session profile found at:\n  {PROFILE_DIR}\n\n"
            "Run this to create one:\n"
            "  python scraper/session_manager.py\n"
        )

    if headless is None:
        headless = config.HEADLESS

    ctx  = _launch(playwright, headless=headless)
    page = ctx.pages[0] if ctx.pages else ctx.new_page()
    return None, ctx, page


def reset_session():
    if os.path.isdir(PROFILE_DIR):
        shutil.rmtree(PROFILE_DIR)
        print(f"[session] Deleted profile: {PROFILE_DIR}")
    else:
        print("[session] No profile to delete.")


# ── CLI ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Quotex session manager")
    ap.add_argument("--reset", action="store_true", help="Wipe saved profile")
    ap.add_argument("--test",  action="store_true", help="Test saved session")
    args = ap.parse_args()

    if args.reset:
        reset_session()
        sys.exit(0)

    if args.test:
        print("[session] Testing saved session…")
        if not profile_exists():
            print(f"[session] ❌  No profile found at: {PROFILE_DIR}")
            print("[session]    Run without --test to create one.")
            sys.exit(1)

        with sync_playwright() as p:
            _, ctx, page = load_browser_with_session(p, headless=False)
            page.goto(config.QUOTEX_URL, wait_until="domcontentloaded", timeout=40_000)
            page.wait_for_timeout(4_000)

            ok  = _is_logged_in(page)
            tag = "✅  Logged in" if ok else "❌  NOT logged in"
            print(f"[session] {tag}  |  URL: {page.url}")

            if not ok:
                print("[session] Session may have expired.")
                print("[session] Run:  python scraper/session_manager.py --reset")
                print("[session] Then: python scraper/session_manager.py")

            input("Press ENTER to close…")
            ctx.close()
        sys.exit(0)

    # Default: setup
    create_session_if_missing()