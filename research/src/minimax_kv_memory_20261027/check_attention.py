"""Small GPU check against independently formed dense attention."""
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent / 'hooks'))
from memory_hooks import concat_attention
from sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn import fa_ver

torch.manual_seed(123)
q, k, v = [torch.randn(13, 2, 128, device='cuda', dtype=torch.bfloat16) for _ in range(3)]
mk, mv = [torch.randn(3, 2, 128, device='cuda', dtype=torch.bfloat16) for _ in range(2)]
cu = torch.tensor([0, 9, 13], device='cuda', dtype=torch.int32)
for memory_length in [0, 3]:
    actual = concat_attention(q, k, v, mk[:memory_length], mv[:memory_length], cu, 0, 128**-.5, fa_ver)
    expected = []
    for a, b in [(0, 9), (9, 13)]:
        kk, vv = k[a:b], v[a:b]
        if a == 0:
            kk = torch.cat([kk, mk[:memory_length]])
            vv = torch.cat([vv, mv[:memory_length]])
        scores = torch.einsum('qhd,khd->hqk', q[a:b].float(), kk.float()) / 128**.5
        expected.append(torch.einsum('hqk,khd->qhd', scores.softmax(-1), vv.float()).to(q.dtype))
    torch.testing.assert_close(actual, torch.cat(expected), atol=.008, rtol=.02)
print('PASS: concatenated KV equals dense reference; packed documents remain isolated')
