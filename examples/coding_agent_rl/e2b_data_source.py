"""Warm the first E2B images during startup and the next batch during rollout."""

import asyncio
import copy
import logging
import os

from slime.data.data_source import RolloutDataSourceWithBuffer
from slime.utils.async_utils import get_async_loop

from . import sandbox, swe

logger = logging.getLogger(__name__)


class E2BDataSource(RolloutDataSourceWithBuffer):
    def __init__(self, args):
        super().__init__(args)
        self.group_limit = None
        if args.num_rollout is None:
            if len(self) % args.rollout_batch_size:
                raise ValueError("Full epochs require a dataset size divisible by rollout_batch_size")
            self.group_limit = len(self) * args.num_epoch
        self.protocol = os.environ.get("SWE_TRAIN_PROTOCOL", swe.PROTOCOL_SCALESWE)
        self.loop = get_async_loop().loop
        self.pending = {}
        self._warm([])

    def _warm(self, current):
        if not int(os.getenv("SWE_E2B_PREPULL_TIMEOUT_SEC", "0")):
            return
        # Only inspect prompts. Never borrow groups, advance indices or shuffle
        # the live dataset before the actual get_samples call.
        prompts = list(current)
        limit = self.group_limit
        if limit is None:
            limit = self.args.num_rollout * self.args.rollout_batch_size
        size = min(self.args.over_sampling_batch_size, limit - self.sample_group_index)
        if size > 0:
            upcoming = self.dataset.samples[self.sample_offset : self.sample_offset + size]
            if len(upcoming) < size:
                dataset = copy.copy(self.dataset)
                if self.args.rollout_shuffle:
                    dataset.shuffle(self.epoch_id + 1)
                upcoming += dataset.samples[: size - len(upcoming)]
            prompts.extend(upcoming)
        images = {swe.get_metadata(sample, self.protocol)["image"] for sample in prompts}
        images.discard(None)
        pending = self.pending
        # Fully async workers can request several groups before the first
        # generation task starts. Keep unfinished pulls alive for those groups.
        for image, future in list(pending.items()):
            if future.done() and (image not in images or future.cancelled() or future.exception() is not None):
                del pending[image]
        for image in images - pending.keys():
            logger.info("Scheduling E2B image ahead of rollout: %s", image)
            pending[image] = asyncio.run_coroutine_threadsafe(sandbox.prepull_image_uncached(image), self.loop)

    def get_samples(self, num_samples):
        # Once all prompts have been issued, only interrupted groups can
        # be retried. Otherwise fast tasks from the next epoch displace stragglers.
        if self.group_limit is not None:
            num_samples = min(num_samples, self.group_limit - self.sample_group_index + len(self.buffer))
            if num_samples <= 0:
                return []
        groups = super().get_samples(num_samples)
        # A retry can start with a completed, segmented trajectory.
        self._warm([next(sample for sample in group if not isinstance(sample, list)) for group in groups])
        sandbox.prefetched_images.set(self.pending.copy())
        return groups

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self._warm([])

    def close(self):
        super().close()
        for future in self.pending.values():
            future.cancel()
        self.pending.clear()
