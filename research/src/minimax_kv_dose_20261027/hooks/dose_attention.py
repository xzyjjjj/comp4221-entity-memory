"""Exact partition-function merge for a uniform historical-logit bias."""
import torch


def biased_attention(q, k, v, mk, mv, cu, document, scale, ver, bias):
    from sglang.kernels.ops.attention.flash_attention import flash_attn_varlen_func
    bounds = cu.tolist()
    base, base_lse, *_ = flash_attn_varlen_func(
        q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu,
        max_seqlen_q=max(b-a for a,b in zip(bounds,bounds[1:])),
        max_seqlen_k=max(b-a for a,b in zip(bounds,bounds[1:])),
        softmax_scale=scale, causal=False, return_softmax_lse=True, ver=ver)
    a, b = bounds[document:document+2]
    if len(mk) == 0:
        return base, torch.zeros((b-a,q.shape[1]),device=q.device), base_lse[:,a:b].T
    qc = torch.tensor([0,b-a],device=q.device,dtype=torch.int32)
    kc = torch.tensor([0,len(mk)],device=q.device,dtype=torch.int32)
    mem, mem_lse, *_ = flash_attn_varlen_func(
        q[a:b], mk, mv, cu_seqlens_q=qc, cu_seqlens_k=kc,
        max_seqlen_q=b-a, max_seqlen_k=len(mk),
        softmax_scale=scale, causal=False, return_softmax_lse=True, ver=ver)
    assert base_lse.shape == (q.shape[1],len(q)), base_lse.shape
    assert mem_lse.shape == (q.shape[1],b-a), mem_lse.shape
    zc, zm = base_lse[:,a:b].T.float(), mem_lse.T.float() + bias
    mass = torch.sigmoid(zm-zc)
    # Chunk merge avoids an extra full-length FP32 QxHxD allocation.
    result = base.clone()
    for start in range(0,b-a,1024):
        stop = min(start+1024,b-a)
        w = mass[start:stop].unsqueeze(-1)
        result[a+start:a+stop] = ((1-w)*base[a+start:a+stop].float()+w*mem[start:stop].float()).to(q.dtype)
    return result, mass, torch.logaddexp(zc,zm)


def record_stats(q, mk, mass, lse, rows, positions, start, scale, bias, labels, path):
    """Full video mass maps + sampled per-source-label weights, no target labels."""
    local = rows - start
    video = mass[local]
    # Source propagated labels are diagnostics, not ground truth identities.
    sample = torch.linspace(0,len(rows)-1,min(512,len(rows)),device=rows.device).long()
    qs = q[rows[sample]].float()
    scores = torch.einsum('qhd,khd->qhk',qs,mk.float()) * scale + bias
    weights = torch.exp(scores-lse[local[sample]].unsqueeze(-1))
    label_tensor = torch.as_tensor(labels,device=q.device)
    by_label = {str(label): weights[...,label_tensor==label].sum(-1).cpu()
                for label in sorted(set(labels))}
    torch.save({'video_mass_mean_heads':video.mean(-1).cpu(),
                'video_mass_max_heads':video.max(-1).values.cpu(),
                'head_mean_video_mass':video.mean(0).cpu(),
                'sample_indices':sample.cpu(), 'sample_label_mass':by_label,
                'positions':positions[rows].cpu() if path.name.startswith('stats_s24_') else None}, path)
    return {'mean_mass_document':float(mass.mean()),'mean_mass_video':float(video.mean()),
            'max_mass_video':float(video.max()),'head_mean_video_mass':video.mean(0).tolist()}
