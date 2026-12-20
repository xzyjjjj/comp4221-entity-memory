import json, os
from pathlib import Path
import torch
STEP=None
TOTAL=None

def install_loop(module):
    original=module.minimax_h3_denoise_loop
    def loop(**kw):
        global TOTAL
        TOTAL=len(kw['sigmas_video'])-1
        forward=kw['model_forward']
        def call(model,fk,step):
            global STEP
            STEP=step
            return forward(model,fk,step)
        kw['model_forward']=call
        prior=kw.get('on_step')
        def on_step(step,video_rows,audio_rows):
            if prior is not None:prior(step,video_rows,audio_rows)
            control=Path(os.environ['CAR_CAPTURE_CONTROL'])
            if step != 48 or not control.exists():return
            from sglang.multimodal_gen.runtime.distributed.parallel_state import get_tp_rank
            if get_tp_rank()!=0:return
            from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_tokens import minimax_h3_unpatchify_video_tokens,minimax_h3_patchify_video_latent
            cfg=json.loads(control.read_text());rows=video_rows[kw['positive'].video_target_slice].detach().cpu().clone()
            assert rows.ndim==2 and rows.shape[1]==96 and rows.shape[0]%(24*42)==0
            nt=rows.shape[0]//(24*42)
            latent=minimax_h3_unpatchify_video_tokens(rows,latent_shape=[nt,24,42,24],patch_size=[1,2,2])
            torch.testing.assert_close(minimax_h3_patchify_video_latent(latent,patch_size=[1,2,2]),rows,rtol=0,atol=0)
            torch.save({'latent':latent,'rows':rows.reshape(nt,24,42,96),'step_zero_based':step,'capture_timing':'after scheduler update','sigma_before':float(kw['sigmas_video'][step]),'sigma_after':float(kw['sigmas_video'][step+1]),'normalized_for_denoiser':True,'row_order':'time,y,x,channel,patch_y,patch_x'},Path(cfg['out'])/f'latent_step{step:02d}.pt')
        kw['on_step']=on_step
        return original(**kw)
    module.minimax_h3_denoise_loop=loop

def install_model(module):
    cls=module.MiniMaxH3DiTModel
    original=cls.__init__
    def init(self,*args,**kwargs):
        original(self,*args,**kwargs)
        state={}
        def before(model,args,kw):
            control=Path(os.environ['CAR_CAPTURE_CONTROL'])
            if not control.exists():
                state.clear();return
            from sglang.multimodal_gen.runtime.distributed.parallel_state import get_tp_rank
            if get_tp_rank()!=0:return
            if module._ulysses_ctx()[0]!=1 or module._ring_world_size()!=1:raise ValueError('Full rows required')
            state.update(cfg=json.loads(control.read_text()),kw=kw)
        def capture(block,args,hidden):
            if 'cfg' not in state or STEP!=TOTAL-1:return
            cfg=state['cfg'];kw=state['kw'];out=Path(cfg['out']);out.mkdir(parents=True,exist_ok=True)
            from temporal_capture import generated_grid
            rows=cls._pos_ids(kw['img_pos_info'],'img_pos_info')
            grid,mapping=generated_grid(hidden,rows,kw['update_mask'],kw['img_position_ids'][0],(768,1344))
            path=out/'layer24_step48.generated.pt'
            assert TOTAL==49 and STEP==48
            torch.save({'hidden':grid,'mapping':mapping,'metadata':{'layer_zero_based':24,'denoise_step_zero_based':STEP,'actual_forward_count':TOTAL,'row_kind':'generated_video','seed':cfg['request']['seed'],'canvas':{'height':768,'width':1344},'request':cfg['request'],'run_id':cfg['run_id'],'capture_method':'read-only block hook'}},path.with_suffix('.tmp'))
            path.with_suffix('.tmp').replace(path)
            (out/'capture_done.json').write_text(json.dumps({'shape':list(grid.shape),'step':STEP,'total':TOTAL}))
        def scan_capture(layer):
            def hook(block,args,hidden):
                if 'cfg' not in state:return
                cfg=state['cfg']
                if not cfg.get('scan') or STEP not in cfg['scan_steps']:return
                kw=state['kw'];out=Path(cfg['out'])
                from temporal_capture import generated_grid
                rows=cls._pos_ids(kw['img_pos_info'],'img_pos_info')
                grid,mapping=generated_grid(hidden,rows,kw['update_mask'],kw['img_position_ids'][0],(768,1344))
                starts=mapping['nominal_frame_starts'];widths=mapping['nominal_frame_widths']
                indices=[int(torch.where((starts<=f)&(f<starts+widths))[0].item()) for f in cfg['selected_frames']]
                torch.save({'hidden':grid[indices].clone(),'frames':cfg['selected_frames'],'time_indices':indices,'layer':layer,'step':STEP},out/f'scan_l{layer:02d}_s{STEP:02d}.pt')
            return hook
        for layer in [8,24,40]:self.blocks[layer].register_forward_hook(scan_capture(layer))
        self.register_forward_pre_hook(before,with_kwargs=True)
        self.blocks[24].register_forward_hook(capture)
    cls.__init__=init

def install_decode(module):
    import hashlib
    import numpy as np
    from PIL import Image
    cls=module.MiniMaxH3DecodingStage
    original=cls.forward
    @torch.no_grad()
    def forward(self,batch,server_args):
        control=Path(os.environ['CAR_CAPTURE_CONTROL'])
        if not control.exists():return original(self,batch,server_args)
        cfg=json.loads(control.read_text());out=Path(cfg['out'])
        from sglang.multimodal_gen.runtime.distributed.parallel_state import get_tp_rank
        if torch.distributed.is_initialized():torch.distributed.barrier()
        snapshot=torch.load(out/'latent_step48.pt',map_location='cpu',weights_only=True)
        torch.testing.assert_close(batch.latents.detach().cpu(),snapshot['latent'],rtol=0,atol=0)
        result=original(self,batch,server_args)
        if get_tp_rank()==0:
            folder=out/'frames';folder.mkdir(exist_ok=True)
            frames=result.output.detach().cpu()
            assert frames.shape[:3]==(1,3,cfg['expected_frames'])
            hashes={}
            for i in cfg['selected_frames']:
                rgb=(np.clip(frames[0,:,i].permute(1,2,0).float().numpy(),0,1)*255).astype(np.uint8)
                path=folder/f'f{i:03d}.png';Image.fromarray(rgb).save(path)
                hashes[str(i)]=hashlib.sha256(path.read_bytes()).hexdigest()
            (out/'decode_audit.json').write_text(json.dumps({'final_snapshot_equals_native_decoder_input':True,'selected_frame_sha256':hashes,'source':'native final decoder lossless keyframes','shape':list(frames.shape)}))
        return result
    cls.forward=forward
