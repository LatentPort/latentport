"""Worker class for the pinned NVIDIA vLLM runner. No global hooks."""
import logging
from vllm.v1.worker.gpu_worker import Worker
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from .bundle import DENSE_DIGEST, DENSE, ADAPTER
from .operator import Operator, first_decode, live_column, state_views

log=logging.getLogger("vllm.lptune")


def verify_base(config, dense=False):
    # Weight format and repository name are irrelevant to a live state edit.
    text = getattr(config,"hf_text_config",None) or getattr(config.hf_config,"text_config",config.hf_config)
    return (getattr(text,"num_hidden_layers",None),getattr(text,"hidden_size",None)) == ((64,5120) if dense else (40,2048))


def draft_budget(config):
    spec = config.speculative_config
    if spec is None:
        return 0
    from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig
    # vLLM uses "dflash" for both generations. Check the resolved
    # implementation, not the name of a Hub repo or the CLI method alone.
    if type(spec.speculator_config) not in (DFlash2SpeculatorConfig, MTPSpeculatorConfig):
        raise RuntimeError("LPTune requires a DFlash2 selector checkpoint or Qwen MTP")
    if (config.scheduler_config.async_scheduling or config.cache_config.use_replayssm
            or spec.enable_adaptive_verification or spec.prefill_context_kv_only
            or spec.rejection_sample_method == "synthetic" or spec.draft_tensor_parallel_size != 1
            or spec.num_speculative_tokens < 1):
        raise RuntimeError("Incompatible LPTune speculative state or scheduling configuration")
    return spec.num_speculative_tokens


class LPTuneRunner(GPUModelRunner):
    def __init__(self,config,device):
        pc=config.parallel_config
        if config.cache_config.enable_prefix_caching:
            if (config.scheduler_config.scheduler_cls != __package__+".scheduler.LPTuneScheduler"
                    or config.scheduler_config.async_scheduling):
                raise RuntimeError("LPTune prefix caching requires its isolated scheduler")
        self.dense = config.additional_config["lptune"]["sha256"] == DENSE_DIGEST
        self.adapter = DENSE if self.dense else ADAPTER
        if (not verify_base(config.model_config, self.dense) or
            not config.model_config.enforce_eager or
            config.lora_config is not None or config.scheduler_config.max_num_seqs!=1 or
            (pc.tensor_parallel_size,pc.pipeline_parallel_size,pc.data_parallel_size)!=(1,1,1)):
            raise RuntimeError("Incompatible LPTune vLLM engine configuration")
        self.lptune_max_drafts = draft_budget(config)
        super().__init__(config,device)
        self.lptune=Operator(config.additional_config["lptune"],device)
        self.edited=set()
        self.lptune_views=None

    def load_model(self, *args, **kwargs):
        if self.dense or not self.use_aux_hidden_state_outputs or not self.lptune_max_drafts:
            return super().load_model(*args, **kwargs)
        from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import get_eagle3_aux_layers_from_config
        from .qwen4 import attach_inputs
        # The standard EAGLE capture expects a single residual stream.
        # Install Qwen4's mixed-input capture after vLLM loads the pair.
        self.use_aux_hidden_state_outputs = False
        try:
            super().load_model(*args, **kwargs)
        finally:
            self.use_aux_hidden_state_outputs = True
        attach_inputs(self.model, get_eagle3_aux_layers_from_config(self.speculative_config))

    def initialize_kv_cache(self,*args,**kwargs):
        super().initialize_kv_cache(*args,**kwargs)
        self.lptune_views=state_views(self.compilation_config.static_forward_context,
                                   self.kv_cache_config.kv_cache_groups, self.dense)
        log.info("%s, %d verified layers, FP32, one edit per response, strength=%g", self.adapter, len(self.lptune_views), self.lptune.strength)

    def finish_requests(self,scheduler_output):
        if scheduler_output.preempted_req_ids:
            raise RuntimeError("LPTune cannot replay a preempted sequence in this build")
        self.edited.difference_update(scheduler_output.finished_req_ids)
        return super().finish_requests(scheduler_output)

    def prepare_attn(self,input_batch):
        tables,slots=super().prepare_attn(input_batch)
        if first_decode(input_batch,self.req_states,self.edited,self.lptune_max_drafts):
            column = live_column(input_batch, self.req_states, self.model_state,
                                 self.cache_config, self.lptune_max_drafts)
            self.lptune.apply(self.lptune_views,tables,column)
            self.edited.add(input_batch.req_ids[0])
            log.info("%s applied to %d layers", self.adapter, len(self.lptune_views))
        return tables,slots


class LPTuneWorker(Worker):
    def _make_model_runner(self):
        return LPTuneRunner(self.vllm_config,self.device)
