"""Run the local TurnLilt browser demo."""
from __future__ import annotations

import asyncio
import webbrowser


def main() -> None:
    """Open a temporary loopback demo in the default browser."""
    from .server import LocalSite

    async def run():
        site = LocalSite()
        try:
            url = await site.serve()
            try:
                opened = await asyncio.to_thread(webbrowser.open, url, new=1)
            except (OSError, webbrowser.Error):
                opened = False
            if not opened:
                raise SystemExit("TurnLilt could not open the default browser.")
            try:
                await asyncio.wait_for(site.authenticated.wait(), timeout=120)
            except TimeoutError:
                raise SystemExit("The TurnLilt browser connection timed out.") from None
            await site.done.wait()
        finally:
            await site.close()

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass
