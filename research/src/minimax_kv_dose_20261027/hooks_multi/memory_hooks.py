"""Process-local experiment hooks; installed model files are not modified."""
import json
import os
from pathlib import Path
import torch

STEP = None
SIGMA = None
STATE = {}


def config():
    p = Path(os.environ['KV_MEMORY_CONTROL'])
    return json.loads(p.read_text()) if p.exists() else None


def rank():
    from sglang.multimodal_gen.runtime.distributed.parallel_state import get_tp_rank
    return get_tp_rank()


def log(row):
    cfg = STATE['cfg']
    with (Path(cfg['out']) / f'audit_rank{rank()}.jsonl').open('a') as f:
        f.write(json.dumps({'step': STEP, **row}) + '\n')


def install_loop(module):
    original = module.minimax_h3_denoise_loop
    def loop(**kw):
        forward = kw['model_forward']
        def call(model, fk, step):
            global STEP, SIGMA
            STEP = step
            SIGMA = float(kw['sigmas_video'][step])
            return forward(model, fk, step)
        kw['model_forward'] = call
        return original(**kw)
    module.minimax_h3_denoise_loop = loop


def concat_attention(q, k, v, mk, mv, cu, document, scale, ver):
    from sglang.kernels.ops.attention.flash_attention import flash_attn_varlen_func
    bounds = cu.tolist()
    end = bounds[document + 1]
    keys = torch.cat([k[:end], mk, k[end:]], dim=0)
    values = torch.cat([v[:end], mv, v[end:]], dim=0)
    kbounds = [b + (len(mk) if i > document else 0) for i, b in enumerate(bounds)]
    cuk = torch.tensor(kbounds, dtype=torch.int32, device=q.device)
    result = flash_attn_varlen_func(q, keys, values, cu_seqlens_q=cu, cu_seqlens_k=cuk,
                                   max_seqlen_q=max(b-a for a,b in zip(bounds, bounds[1:])),
                                   max_seqlen_k=max(b-a for a,b in zip(kbounds, kbounds[1:])),
                                   softmax_scale=scale, causal=False, ver=ver)
    return result[0] if isinstance(result, tuple) else result


def install_model(module):
    original_init = module.MiniMaxH3DiTModel.__init__
    original_core = module._minimax_h3_attention_core_impl

    def core(attention, q, k, v, **kw):
        if not getattr(attention, '_kv_memory_target', False) or not STATE.get('cfg'):
            return original_core(attention, q, k, v, **kw)
        cfg = STATE['cfg']
        layer = attention._kv_memory_layer
        if STEP not in cfg['steps'] or layer not in cfg.get('layers', [24]):
            return original_core(attention, q, k, v, **kw)
        assert not kw.get('ulysses_active')
        rows = STATE['rows']
        cu = kw['cu_seqlens']
        bounds = cu.tolist()
        documents = [i for i, (a,b) in enumerate(zip(bounds, bounds[1:]))
                     if int(rows.min()) >= a and int(rows.max()) < b]
        assert len(documents) == 1, bounds
        doc = documents[0]
        if cfg['mode'] == 'capture':
            selected = rows[torch.tensor(cfg['indices'], device=rows.device)]
            bank = {'k': k.index_select(0, selected).detach().cpu(),
                    'v': v.index_select(0, selected).detach().cpu(),
                    'positions': STATE['positions'].index_select(0, selected).detach().cpu(),
                    'person_labels': cfg['person_labels'], 'step': STEP, 'sigma': SIGMA,
                    'layer': layer, 'tp_rank': rank(), 'tp_size': attention.tp_size,
                    'source_rows': selected.detach().cpu(), 'key_stage': 'post_qk_norm_post_rope'}
            torch.save(bank, Path(cfg['out']) / f'memory_l{layer:02d}_s{STEP:02d}_r{rank()}.pt')
            out = original_core(attention, q, k, v, **kw)
            if STEP == cfg['steps'][0]:
                from sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn import fa_ver
                check = concat_attention(q, k, v, k[:0], v[:0], cu, doc,
                                         attention._attention_impl.softmax_scale, fa_ver)
                error = (check.float() - out.float()).abs().max().item()
                torch.testing.assert_close(check, out, atol=0, rtol=0)
                log({'event': 'empty_memory_backend_parity', 'max_abs_difference': error})
            log({'event': 'capture', 'layer': layer, 'memory_tokens': len(selected), 'heads': k.shape[1],
                 'head_dim': k.shape[2], 'sigma': SIGMA, 'document_bounds': bounds})
            return out
        if cfg['mode'] == 'inject':
            bank = torch.load(Path(cfg['memory']) / f'memory_l{layer:02d}_s{STEP:02d}_r{rank()}.pt',
                              map_location=q.device, weights_only=True)
            assert bank['step'] == STEP and bank['tp_size'] == attention.tp_size and bank['layer'] == layer
            assert abs(bank['sigma'] - SIGMA) < 1e-7
            mk, mv = bank['k'], bank['v']
            assert mk.shape[1:] == k.shape[1:] and mk.dtype == k.dtype
            from sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn import fa_ver
            if attention._attention_impl is None:
                attention._set_attention_backend(module.get_attn_backend(
                    attention.head_dim, q.dtype, supported_attention_backends=attention._supported_attention_backends))
            from dose_attention import biased_attention, record_stats
            scale = attention._attention_impl.softmax_scale
            out, mass, lse = biased_attention(q, k, v, mk, mv, cu, doc, scale, fa_ver, cfg.get('bias', 0.0))
            stats = record_stats(q, mk, mass, lse, rows, STATE['positions'], bounds[doc], scale,
                                 cfg.get('bias', 0.0), bank['person_labels'],
                                 Path(cfg['out']) / f'stats_l{layer:02d}_s{STEP:02d}_r{rank()}.pt')
            log({'event': 'memory_read', 'bias': cfg.get('bias', 0.0), 'layer': layer, **stats})
            assert torch.isfinite(out).all()
            if STEP == cfg['steps'][0]:
                baseline = original_core(attention, q, k, v, **kw)
                delta = (out.float() - baseline.float())
                log({'event': 'first_injection_effect', 'layer': layer, 'relative_l2': float(delta.norm() / baseline.float().norm()),
                     'max_abs_difference': float(delta.abs().max())})
                diagnostic = STATE.get('block_diagnostic')
                if diagnostic is not None:
                    sample, residual, gates, indices = diagnostic
                    projected, _ = attention.out_proj(out[sample].reshape(len(sample), -1))
                    reference, _ = attention.out_proj(baseline[sample].reshape(len(sample), -1))
                    gated = module._modulate_gate(residual.clone(), gates, projected, indices, dtype=torch.bfloat16)
                    gated_ref = module._modulate_gate(residual.clone(), gates, reference, indices, dtype=torch.bfloat16)
                    log({'event': 'residual_effect', 'layer': layer,
                         'sample_video_queries': len(sample),
                         'projected_relative_l2': float((projected.float()-reference.float()).norm()/reference.float().norm()),
                         'gated_delta_over_residual_l2': float((gated.float()-gated_ref.float()).norm()/residual.float().norm()),
                         'gate_mean_abs': float(gates[indices].float().abs().mean())})
            log({'event': 'injection', 'layer': layer, 'memory_tokens': len(mk), 'sigma': SIGMA,
                 'q_tokens': len(q), 'kv_tokens': len(k) + len(mk), 'document_bounds': bounds})
            return out
        return original_core(attention, q, k, v, **kw)
    module._minimax_h3_attention_core_impl = core

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        def block_before(layer):
            def observe(block, args, kw):
                cfg = STATE.get('cfg')
                STATE.pop('block_diagnostic', None)
                if not cfg or cfg['mode'] != 'inject' or STEP != cfg['steps'][0] or layer not in cfg.get('layers', [24]):
                    return
                params = kw.get('adaln_params')
                if params is None:
                    params = block.adaln_proj(kw['adaln_input'])
                rows = STATE['rows'][::128]
                STATE['block_diagnostic'] = (rows, args[0][rows].clone(), params[2], kw['combined_indices'][rows])
            return observe
        for layer, block in enumerate(self.blocks):
            block.attn._kv_memory_target = True
            block.attn._kv_memory_layer = layer
            block.attn.bcg_breakpoint = False
            block.register_forward_pre_hook(block_before(layer), with_kwargs=True)
        def before(model, args, kw):
            cfg = config()
            STATE.clear()
            if cfg is None:
                return
            assert module._ulysses_ctx()[0] == 1 and module._ring_world_size() == 1
            rows = model._pos_ids(kw['img_pos_info'], 'img_pos_info')
            rows = rows[kw['update_mask'].reshape(-1).bool()]
            STATE.update(cfg=cfg, rows=rows, positions=kw['img_position_ids'][0])
            if cfg['mode'] == 'capture' and STEP == cfg['steps'][0]:
                old = torch.load(cfg['source_capture'], map_location='cpu', weights_only=True, mmap=True)
                torch.testing.assert_close(STATE['positions'][rows].cpu().double(),
                                           old['mapping']['positions'].reshape(-1, 3), rtol=0, atol=0)
        self.register_forward_pre_hook(before, with_kwargs=True)
    module.MiniMaxH3DiTModel.__init__ = init


def install_decode(module):
    import hashlib
    import numpy as np
    from PIL import Image
    original = module.MiniMaxH3DecodingStage.forward
    def forward(self, batch, server_args):
        result = original(self, batch, server_args)
        cfg = config()
        if cfg and rank() == 0:
            out = Path(cfg['out'])
            frames = result.output.detach().cpu()
            assert frames.shape[:3] == (1, 3, 192), frames.shape
            folder = out / 'frames'
            folder.mkdir(exist_ok=True)
            hashes = {}
            for i in [0, 24, 48, 60, 72, 96, 110, 144, 168, 191]:
                rgb = (np.clip(frames[0, :, i].permute(1, 2, 0).float().numpy(), 0, 1) * 255).astype(np.uint8)
                p = folder / f'f{i:03d}.png'
                Image.fromarray(rgb).save(p)
                hashes[str(i)] = hashlib.sha256(p.read_bytes()).hexdigest()
            (out / 'decode.json').write_text(json.dumps({'shape': list(frames.shape), 'sha256': hashes}, indent=2))
        return result
    module.MiniMaxH3DecodingStage.forward = forward
