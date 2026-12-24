"""The single-sequence scheduler owns cache keys, the GPU worker owns the edit."""
from vllm.v1.core.sched.scheduler import Scheduler
from .cache import isolate_tail


class LPTuneScheduler(Scheduler):
    def add_request(self, request):
        isolate_tail(request, self.hash_block_size)
        return super().add_request(request)
