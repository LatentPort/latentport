"""Worker class for the pinned NVIDIA vLLM runner. No global hooks."""
import logging
from pathlib import Path
from vllm.v1.worker.gpu_worker import Worker
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from .cli import REVISIONS
from .operator import Operator, first_decode, state_views

log=logging.getLogger("vllm.lptune")


def verify_base(config):
    # The offline Hub resolver canonicalizes the repository ID to its snapshot.
    path=Path(config.model)
    identity_ok=any(
        (config.model == repo or path.parts[-3:] == ("models--"+repo.replace("/", "--"),"snapshots",rev))
        and config.revision == rev and config.tokenizer_revision == rev
        for repo, rev in REVISIONS.items()
    )
    return (identity_ok
            and config.hf_config.architectures==["Qwen4MoeForConditionalGeneration"])


class LPTuneRunner(GPUModelRunner):
    def __init__(self,config,device):
        pc=config.parallel_config
        if (not verify_base(config.model_config) or config.cache_config.enable_prefix_caching or
            config.speculative_config is not None or not config.model_config.enforce_eager or
            config.lora_config is not None or config.scheduler_config.max_num_seqs!=1 or
            (pc.tensor_parallel_size,pc.pipeline_parallel_size,pc.data_parallel_size)!=(1,1,1)):
            raise RuntimeError("Incompatible LPTune vLLM engine configuration")
        super().__init__(config,device)
        self.lptune=Operator(config.additional_config["lptune"],device)
        self.edited=set()
        self.lptune_views=None

    def initialize_kv_cache(self,*args,**kwargs):
        super().initialize_kv_cache(*args,**kwargs)
        self.lptune_views=state_views(self.compilation_config.static_forward_context,
                                   self.kv_cache_config.kv_cache_groups)
        log.info("LPTune-Qwen4-35b-Efficient, 30/30 verified layers, FP32, one edit per response, strength=%g", self.lptune.strength)

    def finish_requests(self,scheduler_output):
        if scheduler_output.preempted_req_ids:
            raise RuntimeError("LPTune cannot replay a preempted sequence in this build")
        self.edited.difference_update(scheduler_output.finished_req_ids)
        return super().finish_requests(scheduler_output)

    def prepare_attn(self,input_batch):
        tables,slots=super().prepare_attn(input_batch)
        if first_decode(input_batch,self.req_states,self.edited):
            self.lptune.apply(self.lptune_views,tables)
            self.edited.add(input_batch.req_ids[0])
            log.info("LPTune-Qwen4-35b-Efficient applied to 30 layers")
        return tables,slots


class LPTuneWorker(Worker):
    def _make_model_runner(self):
        return LPTuneRunner(self.vllm_config,self.device)
