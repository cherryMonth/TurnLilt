"""Thin entry point. No device or model is opened by --help."""

import argparse
import os
import secrets
import sys


def main():
    parser = argparse.ArgumentParser(prog="turnlilt")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("demo", help="open the single-user browser demo")
    serve = commands.add_parser("serve", help="run the authenticated loopback v1 API")
    serve.add_argument("--origin", help="one allowed browser origin, e.g. http://127.0.0.1:8000")
    serve.add_argument("--port", type=int, default=17865)
    args = parser.parse_args()
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ["PIPECAT_SMART_TURN_LOG_DATA"] = "0"

    if args.action == "demo":
        from .demo import main as demo
        return demo()

    from aiohttp import web
    from .server import create_app

    if not 1 <= args.port <= 65535:
        parser.error("Expected a TCP port from 1 to 65535")
    token = os.environ.pop("TURNLILT_TOKEN", None)
    show = token is None
    if show:
        if not sys.stderr.isatty():
            parser.error("Non-interactive servers require TURNLILT_TOKEN")
        token = secrets.token_urlsafe(32)
    try:
        app = create_app(token, origin=args.origin)
    except ValueError as exc:
        parser.error(str(exc))

    def announce(message):
        print(message, file=sys.stderr)
        if show:
            print("Local session token (do not share):", token, file=sys.stderr)

    web.run_app(app, host="127.0.0.1", port=args.port, access_log=None, print=announce)


if __name__ == "__main__":
    main()
