"""Select the sandbox used for both coding rollouts and fresh-image grading."""

import asyncio
import logging
import os
from concurrent.futures import Future
from contextvars import ContextVar

import aiohttp

from slime.agent.sandbox import E2BSandbox, Sandbox

logger = logging.getLogger(__name__)


def create_sandbox(image: str) -> Sandbox:
    provider = os.environ.get("SWE_SANDBOX_PROVIDER", "sunabako")
    if provider == "e2b":
        return E2BSandbox(image)
    if provider == "sunabako":
        from .sunabako_sandbox import SunabakoSandbox

        return SunabakoSandbox(image)
    raise ValueError(f"Unknown SWE_SANDBOX_PROVIDER={provider!r}; expected e2b or sunabako")


# Concurrent samples of a GRPO group share one poller on the rollout loop.
_pulls: dict[tuple[asyncio.AbstractEventLoop, str], tuple[asyncio.Task, set]] = {}
# Slime creates generation tasks in the context of the data source read.
prefetched_images: ContextVar[dict[str, Future]] = ContextVar("prefetched_images", default={})


async def prepull_image(image: str) -> None:
    if future := prefetched_images.get().get(image):
        await asyncio.shield(asyncio.wrap_future(future))
    else:
        await prepull_image_uncached(image)


async def prepull_image_uncached(image: str) -> None:
    timeout = int(os.environ.get("SWE_E2B_PREPULL_TIMEOUT_SEC", "0"))
    if not timeout or os.environ.get("SWE_SANDBOX_PROVIDER") != "e2b":
        return

    key = (asyncio.get_running_loop(), image)
    if key not in _pulls:
        _pulls[key] = (asyncio.create_task(asyncio.wait_for(_poll_image(image), timeout)), set())
    task, waiters = _pulls[key]
    waiter = asyncio.current_task()
    waiters.add(waiter)
    try:
        await asyncio.shield(task)
    finally:
        waiters.remove(waiter)
        if not waiters:
            del _pulls[key]
            task.cancel()


async def _poll_image(image: str) -> None:
    url = os.environ["E2B_API_URL"].rstrip("/") + "/prepull"
    headers = {"X-API-Key": os.environ["E2B_API_KEY"]}
    logger.info("E2B pre-pulling %s", image)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as client:
        while True:
            try:
                async with client.post(url, headers=headers, json={"images": [image]}, allow_redirects=False) as resp:
                    if resp.status != 200:
                        raise RuntimeError(f"E2B pre-pull HTTP {resp.status} for {image}")
                    (row,) = (await resp.json())["images"]
            except (asyncio.TimeoutError, aiohttp.ClientConnectionError):
                logger.warning("E2B pre-pull connection interrupted for %s, retrying", image)
            else:
                if row["image"] != image:
                    raise ValueError(f"E2B pre-pull response does not match {image}")
                status = row["status"]
                if status == "succeeded":
                    logger.info("E2B image ready: %s", image)
                    return
                if status not in ("accepted", "running", "unknown"):
                    raise RuntimeError(f"E2B pre-pull {status} for {image}: {row.get('error_code')}")
            await asyncio.sleep(5)
