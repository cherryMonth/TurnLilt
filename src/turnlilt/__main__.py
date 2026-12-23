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
    airi = commands.add_parser("airi", help="serve local audio for an authorized AIRI host only")
    callers = airi.add_mutually_exclusive_group()
    callers.add_argument("--origin", help="trusted local AIRI web origin, e.g. http://localhost:5173")
    callers.add_argument("--desktop-file-origin", action="store_true",
                         help="also accept authenticated desktop requests with opaque Origin null")
    airi.add_argument("--port", type=int, default=17866)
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
    for_airi = args.action == "airi"
    variable = "TURNLILT_AIRI_TOKEN" if for_airi else "TURNLILT_TOKEN"
    token = os.environ.pop(variable, None)
    show = token is None
    if show:
        if not sys.stderr.isatty():
            parser.error(f"Non-interactive servers require {variable}")
        token = secrets.token_urlsafe(32)
    try:
        if for_airi and args.origin == "null":
            parser.error("Use --desktop-file-origin for an opaque desktop renderer")
        origin = "null" if for_airi and args.desktop_file_origin else args.origin
        app = create_app(token, origin=origin, airi=for_airi)
    except ValueError as exc:
        parser.error(str(exc))

    def announce(message):
        print(message, file=sys.stderr)
        if show:
            print("Local session token (do not share):", token, file=sys.stderr)

    web.run_app(app, host="127.0.0.1", port=args.port, access_log=None, print=announce)


if __name__ == "__main__":
    main()
