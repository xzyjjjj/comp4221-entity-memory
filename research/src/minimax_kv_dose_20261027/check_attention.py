import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).parent/'hooks'))
from dose_attention import biased_attention
from memory_hooks import concat_attention
from sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn import fa_ver

torch.manual_seed(123)
q,k,v=[torch.randn(29,3,128,device='cuda',dtype=torch.bfloat16) for _ in range(3)]
mk,mv=[torch.randn(7,3,128,device='cuda',dtype=torch.bfloat16) for _ in range(2)]
cu=torch.tensor([0,5,23,29],device='cuda',dtype=torch.int32)
for n in [0,7]:
    previous=None
    for bias in [0.,2.,4.]:
        actual,mass,lse=biased_attention(q,k,v,mk[:n],mv[:n],cu,1,128**-.5,fa_ver,bias)
        expected=[]
        for a,b in [(0,5),(5,23),(23,29)]:
            kk,vv=k[a:b],v[a:b]
            if a==5:
                kk,vv=torch.cat([kk,mk[:n]]),torch.cat([vv,mv[:n]])
            scores=torch.einsum('qhd,khd->qhk',q[a:b].float(),kk.float())/128**.5
            if a==5 and n:
                scores[...,-n:]+=bias
                emass=scores.softmax(-1)[...,-n:].sum(-1)
                torch.testing.assert_close(mass,emass,atol=2e-5,rtol=2e-4)
            expected.append(torch.einsum('qhk,khd->qhd',scores.softmax(-1),vv.float()).to(q.dtype))
        torch.testing.assert_close(actual,torch.cat(expected),atol=.008,rtol=.02)
        if bias==0:
            old=concat_attention(q,k,v,mk[:n],mv[:n],cu,1,128**-.5,fa_ver)
            torch.testing.assert_close(actual,old,atol=.008,rtol=.02)
        if previous is not None:
            assert (mass>=previous).all()
            torch.testing.assert_close(actual[:5],prior_output[:5],atol=0,rtol=0)
            torch.testing.assert_close(actual[23:],prior_output[23:],atol=0,rtol=0)
        previous,prior_output=mass,actual
        print('PASS',n,bias,'mean_mass',mass.mean().item(),flush=True)
print('PASS dense-reference, zero-bias concat parity, packed isolation, monotonic memory mass')
