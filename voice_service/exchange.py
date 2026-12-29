"""Coordinate a single dialogue socket and its two child tasks."""

import asyncio
import logging


def cancel_once(task):
    # A second cancel can interrupt an async generator's finally block.
    if task is not None and not task.done() and not task.cancelling():
        task.cancel()


class Exchange:
    def __init__(self, listener):
        self.listener = listener
        self.sender = self.receiver = None
        self.terminal = False
        self.rejected = False

    def stop(self, reason):
        # Schedule output cancellation before an already-ready frame can play.
        cancel_once(self.receiver)
        cancel_once(self.sender)
        if self.listener:
            self.listener._stop_input(reason)

    async def run(self, ws, sending, receiving):
        self.sender = asyncio.create_task(sending)
        self.receiver = asyncio.create_task(receiving(self.sender))
        try:
            await asyncio.wait((self.sender, self.receiver), return_when=asyncio.FIRST_COMPLETED)
            # The gate cancels input only. Keep playing its spoken notice.
            if self.sender.done() and not self.rejected:
                await self.sender
            await self.receiver
        except asyncio.CancelledError:
            if self.terminal:
                self.stop("interrupted")
            else:
                self.stop("upstream_cancelled" if self.sender.cancelled() else "interrupted")
            raise
        except Exception:
            self.stop("failed")
            raise
        finally:
            cancel_once(self.receiver)
            cancel_once(self.sender)
            if not self.terminal:
                # Release the device first. Never wait on slow upstream cleanup
                # before telling the server to drop queued or active work.
                await asyncio.gather(self.receiver, return_exceptions=True)
                try:
                    async with asyncio.timeout(.1):
                        await ws.send('{"type":"cancel"}')
                except Exception:
                    # The enclosing websocket context also cancels by disconnect.
                    logging.getLogger(__name__).debug("Cancel frame unavailable", exc_info=True)
            await asyncio.gather(self.receiver, self.sender, return_exceptions=True)
