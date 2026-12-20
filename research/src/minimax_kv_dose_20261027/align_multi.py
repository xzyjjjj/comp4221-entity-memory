"""Align new multilayer source banks; original post-RoPE K remains separate."""
import json
from pathlib import Path
import sys
import torch
from safetensors import safe_open

torch.set_num_threads(4)
source=Path(sys.argv[1]);dest=Path(sys.argv[2])
assert (source/'complete.json').exists()
dest.mkdir(exist_ok=False)
weights=Path('@ROOT@/models/MiniMax-H3/FL2VA/transformer')
index=json.loads((weights/'model.safetensors.index.json').read_text())
with safe_open(weights/index['weight_map']['rope.inv_freq'],framework='pt',device='cpu') as f:freq=f.get_tensor('rope.inv_freq').float()
assert freq.shape==(16,)
half=torch.cat([919*freq,torch.zeros(32)]);phase=torch.cat([half,half])
records=[]
for path in sorted(source.glob('memory_l*_r*.pt')):
    bank=torch.load(path,weights_only=True,map_location='cpu')
    assert 'time_origin_offset' not in bank
    key=bank['k'];a=key[...,:96].float()
    rotated=torch.cat([a*phase.cos()+torch.cat([-a[...,48:],a[...,:48]],-1)*phase.sin(),key[...,96:].float()],-1).to(key.dtype)
    error=((rotated.float().norm(dim=-1)-key.float().norm(dim=-1)).abs()/key.float().norm(dim=-1).clamp_min(1e-8)).max().item()
    assert error<.01
    bank['k']=rotated;bank['source_positions']=bank['positions'].clone();bank['positions'][:,0]+=919
    bank['time_origin_offset']=919.;bank['key_stage']='post-RoPE key rebased +919; original saved separately'
    torch.save(bank,dest/path.name)
    records.append({'file':path.name,'max_norm_error':error})
assert records
(dest/'alignment.json').write_text(json.dumps({'source':str(source),'shift':919,'files':records},indent=2))
print('Aligned',len(records),'banks')
