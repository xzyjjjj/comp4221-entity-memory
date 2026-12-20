"""Summarize measured memory mass and render actual generated frames."""
import json
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image,ImageDraw

torch.set_num_threads(4)
ROOT=Path(__file__).resolve().parent
OLD=Path('@ROOT@/data/minimax_kv_memory_20261027')
DATA=ROOT/'data'
FIG=ROOT/'figures'
FIG.mkdir(exist_ok=True)
MAPPING=torch.load('@ROOT@/src/minimax_car_hidden_seats/position_probe_20261018/segment2/layer24_step48.generated.pt',weights_only=True,mmap=True,map_location='cpu')['mapping']
SHAPE=tuple(MAPPING['shape'][:3])
# Diagnostic only: approximate boxes drawn from the existing baseline f060;
# never supplied to the generation hooks. Normalized image x0,y0,x1,y1.
ROIS={'front':(.57,.28,.80,.75),'rear':(.34,.30,.58,.79)}

def video_diff(a,b):
    aa,bb=cv2.VideoCapture(str(a)),cv2.VideoCapture(str(b))
    diffs=[];maximum=0
    while True:
        ra,fa=aa.read();rb,fb=bb.read()
        assert ra==rb
        if not ra: break
        d=np.abs(fa.astype(np.int16)-fb.astype(np.int16))
        diffs.append(float(d.mean()));maximum=max(maximum,int(d.max()))
    aa.release();bb.release()
    assert len(diffs)==192,len(diffs)
    return dict(frames=len(diffs),mean_pixel_difference=float(np.mean(diffs)),max_pixel_difference=maximum)

def main(names):
    summary={}
    for name in names:
        folder=DATA/name
        if not (folder/'complete.json').exists():continue
        s={'vs_old_baseline':video_diff(folder/'video.mp4',OLD/'baseline_replay/video.mp4')}
        if name != 'dose_b0' and (DATA/'dose_b0/video.mp4').exists():
            s['vs_new_b0']=video_diff(folder/'video.mp4',DATA/'dose_b0/video.mp4')
        if name=='dose_b0':s['vs_old_concat_b0']=video_diff(folder/'video.mp4',OLD/'midlate_24_48/video.mp4')
        reads=[]
        for p in folder.glob('audit_rank*.jsonl'):
            reads.extend(json.loads(line) for line in p.read_text().splitlines() if json.loads(line)['event']=='memory_read')
        if reads:
            s['mean_video_memory_mass']=float(np.mean([r['mean_mass_video'] for r in reads]))
            s['mean_document_memory_mass']=float(np.mean([r['mean_mass_document'] for r in reads]))
            s['per_step']={str(step):float(np.mean([r['mean_mass_video'] for r in reads if r['step']==step])) for step in sorted(set(r['step'] for r in reads))}
            s['per_layer']={str(layer):float(np.mean([r['mean_mass_video'] for r in reads if r.get('layer',24)==layer])) for layer in sorted(set(r.get('layer',24) for r in reads))}
        maps=[]
        label_roi={}
        for p in sorted(folder.glob('stats_*_r*.pt')):
            saved=torch.load(p,weights_only=True,map_location='cpu')
            v=saved['video_mass_mean_heads'].numpy().reshape(SHAPE)
            maps.append(v)
            si=saved['sample_indices'].numpy()
            yy=(si//SHAPE[2])%SHAPE[1];xx=si%SHAPE[2]
            for roi,(x0,y0,x1,y1) in ROIS.items():
                keep=(xx>=int(x0*SHAPE[2]))&(xx<int(np.ceil(x1*SHAPE[2])))&(yy>=int(y0*SHAPE[1]))&(yy<int(np.ceil(y1*SHAPE[1])))
                for label,m in saved['sample_label_mass'].items():
                    label_roi.setdefault(roi,{}).setdefault(label,[]).append(float(m.numpy()[keep].mean()))
        if maps:
            s['sampled_source_label_mass_by_roi']={roi:{label:float(np.mean(values)) for label,values in labels.items()} for roi,labels in label_roi.items()}
            average=np.mean(maps,axis=0)
            s['diagnostic_roi_mass']={}
            for roi,(x0,y0,x1,y1) in ROIS.items():
                h,w=SHAPE[1:]
                region=average[:,int(y0*h):int(np.ceil(y1*h)),int(x0*w):int(np.ceil(x1*w))]
                starts=MAPPING['nominal_frame_starts'].numpy()
                s['diagnostic_roi_mass'][roi]={'all_times':float(region.mean()), 'nominal_frames_48_110':float(region[(starts>=47)&(starts<=110)].mean())}
            np.save(FIG/f'{name}_mean_mass.npy',average)
        summary[name]=s
    (ROOT/'metrics.json').write_text(json.dumps({'shape':SHAPE,'diagnostic_rois':ROIS,'roi_note':'approximate fixed boxes from old baseline; evaluation only, not generation guidance','variants':summary},indent=2))
    names=[n for n in names if (DATA/n/'complete.json').exists()]
    for part,frames in [('early',[24,48,60,72]),('late',[96,110,144,191])]:
        canvas=Image.new('RGB',(448*(len(names)+1),280*len(frames)),'white')
        draw=ImageDraw.Draw(canvas)
        for row,frame in enumerate(frames):
            for col,name in enumerate(['old_baseline']+names):
                folder=OLD/'baseline_replay' if name=='old_baseline' else DATA/name
                picture=Image.open(folder/'frames'/f'f{frame:03d}.png').convert('RGB')
                draw.text((448*col+5,280*row+5),f'{name} f{frame:03d}',fill='black')
                canvas.paste(picture.resize((448,256)),(448*col,280*row+24))
        canvas.save(FIG/f'comparison_{part}.jpg',quality=95)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main(sys.argv[1:] or ['baseline_replay','dose_b0','dose_b2','dose_b4'])
