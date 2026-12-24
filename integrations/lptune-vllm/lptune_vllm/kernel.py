"""One parallel program per group of keys, contiguous along K in [head,V,K]."""
import triton
import triton.language as tl


@triton.jit
def _lptune(s,b,g,strength):
    head=tl.program_id(0)
    k=tl.program_id(1)*32+tl.arange(0,32)
    v=tl.arange(0,128)
    idx=head*16384+v[:,None]*128+k[None,:]
    val=tl.load(s+idx)
    rms=tl.sqrt(tl.sum(val*val,axis=0)/128.+1.e-12)
    gain=tl.load(g+head*128+k)
    bias=tl.load(b+idx)
    tl.store(s+idx,val+(0.07*strength)*(bias+gain[None,:]*(val/rms[None,:])))


def edit(state,b,g,strength=1.0):
    _lptune[(state.shape[0],4)](state,b,g,strength)
