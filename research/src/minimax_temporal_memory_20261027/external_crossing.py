"""Two external crossing clips, manually prompted SAM labels; no fitting/tuning."""
import argparse
import hashlib
import json
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch import nn

from common import *
from run import create_frame, propagation, FG, EMB

EXPANSION = DATA / 'expansion_20261026'
FRAMES = [0, 26, 53, 80, 106]
# Coordinates are on a 336x192 rendering of each original frame, without sheet headers.
# ID1 starts left and ends right; identities were visually checked using hair/face/clothing details.
BOXES = {
    '49_multi_s261049': [
        [[65, 0, 130, 192], [202, 0, 259, 192]],
        [[92, 0, 160, 192], [193, 0, 254, 192]],
        [[133, 0, 190, 192], [174, 10, 219, 192]],
        [[166, 0, 224, 192], [126, 10, 178, 192]],
        [[196, 0, 261, 192], [95, 0, 145, 192]],
    ],
    '27_multi_s261027': [
        [[42, 14, 121, 192], [219, 6, 295, 192]],
        [[76, 14, 146, 192], [206, 9, 281, 192]],
        [[114, 15, 177, 192], [157, 5, 238, 192]],
        [[179, 18, 233, 192], [125, 7, 202, 192]],
        [[210, 16, 280, 192], [88, 9, 170, 192]],
    ],
}


def annotate():
    sys.path.insert(0, '@ROOT@/src/sam2')
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from report import overlay, mixed_text
    model = SAM2ImagePredictor(build_sam2('configs/sam2.1/sam2.1_hiera_b+.yaml',
                                        '@ROOT@/src/sam2/checkpoints/sam2.1_hiera_base_plus.pt', device='cuda:0'))
    rows = []
    for cid, frame_boxes in BOXES.items():
        sheet = Image.new('RGB', (896, 286 * 5), 'white')
        draw = ImageDraw.Draw(sheet)
        for j, (f, boxes) in enumerate(zip(FRAMES, frame_boxes)):
            source = EXPANSION / 'clips' / cid / 'frames' / f'f{f:03d}.png'
            image = np.array(Image.open(source).convert('RGB'))
            with torch.inference_mode():
                model.set_image(image)
            masks, sam_scores = [], []
            for i, box in enumerate(boxes):
                other = boxes[1-i]
                point = [(box[0] + box[2]) / 2, 85]
                negative = [(other[0] + other[2]) / 2, 85]
                with torch.inference_mode():
                    m, scores, _ = model.predict(box=np.array(box) * 4,
                                                point_coords=np.array([point, negative]) * 4,
                                                point_labels=np.array([1, 0]), multimask_output=False)
                masks.append(m[0].astype(bool))
                sam_scores.append(float(scores[0]))
            labels = np.zeros(image.shape[:2], np.uint16)
            for i, mask in enumerate(masks):
                labels[mask] = i + 1
            overlap = masks[0] & masks[1]
            labels[overlap] = 65535
            target = OUT / 'external_labels' / cid
            target.mkdir(parents=True, exist_ok=True)
            Image.fromarray(labels).save(target / f'f{f:03d}_instance.png')
            sheet.paste(Image.fromarray(image).resize((448, 256)), (0, j*286+28))
            sheet.paste(overlay(Image.fromarray(image), labels).resize((448, 256)), (448, j*286+28))
            mixed_text(draw, (4, j*286+3), f'{cid} f{f:03d} 原图')
            mixed_text(draw, (452, j*286+3), '视觉指定身份＋SAM辅助区域，待审核')
            rows.append({'clip': cid, 'frame': f, 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                         'boxes_336x192': boxes, 'sam_scores': sam_scores,
                         'overlap_ignored': int(overlap.sum()), 'areas': [int((labels == i).sum()) for i in [1, 2]]})
        sheet.save(HOME / 'figures' / f'{cid}_annotation.png')
    save('external_annotations.json', {'status': 'SAM proposals pending visual inspection',
        'selection': 'two same-clothing clips whose original contact sheets visibly show left-right exchange; selection before inference, not representative random sample',
        'identities': {'49_multi_s261049': 'ID1 curly-haired glasses man; ID2 ponytail woman',
                       '27_multi_s261027': 'ID1 dark-haired bearded man; ID2 lighter-haired man'}, 'frames': rows})


def evaluate():
    from report import sheet, pct, NAMES
    selected = json.loads((HOME / 'selection.json').read_text())
    review = json.loads((HOME / 'external_visual_review.json').read_text())
    annotations = json.loads((HOME / 'external_annotations.json').read_text())
    assert set(review['clips']) == set(BOXES)
    hashes = {(r['clip'], r['frame']): r['source_sha256'] for r in annotations['frames']}
    cp = torch.load(FG, weights_only=True, map_location='cuda')
    ec = torch.load(EMB, weights_only=True, map_location='cuda')
    mean, scale = cp['normalization']['mean'], cp['normalization']['scale']
    norm = mean.cpu().numpy(), scale.cpu().numpy()
    fg = nn.Sequential(nn.Linear(5376, 32), nn.GELU(), nn.Linear(32, 16)).cuda().eval()
    emb = nn.Sequential(nn.Linear(5376, 32), nn.GELU(), nn.Linear(32, 128)).cuda().eval()
    fg.load_state_dict(cp['state'])
    emb.load_state_dict(ec['state'])
    matches, tracking, props = [], [], []
    for cid in BOXES:
        capture = torch.load(str(EXPANSION / 'clips' / cid / 'layer24_step48.generated.pt'), weights_only=True, mmap=True)
        starts = capture['mapping']['nominal_frame_starts'].numpy()
        widths = capture['mapping']['nominal_frame_widths'].numpy()
        fs = []
        for f in FRAMES:
            ix = np.flatnonzero((starts <= f) & (f < starts + widths))
            assert len(ix) == 1
            raw = capture['hidden'][int(ix[0])].float().reshape(-1, 5376).numpy()
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                x = (torch.as_tensor(raw, device='cuda') - mean) / scale
                prob = grid(fg(x).float().sigmoid().cpu().numpy())
                e = grid(emb(x).float().reshape(1008, 16, 8).cpu().numpy())
            pred = filter_small(mean_shift(e, prob >= .5, 1., 20261027 + f), 64)
            image = EXPANSION / 'clips' / cid / 'frames' / f'f{f:03d}.png'
            assert hashlib.sha256(image.read_bytes()).hexdigest() == hashes[cid, f]
            gt = OUT / 'external_labels' / cid / f'f{f:03d}_instance.png'
            fs.append(create_frame(f'ext_{cid}_f{f:03d}', raw, e, prob, pred,
                      np.array(Image.open(image).convert('RGB')), np.array(Image.open(gt)), *norm,
                      metadata={'clip': cid, 'scene': 'sameblue', 'frame': f, 'time': f/24,
                                'source': str(image), 'gt_path': str(gt), 'has_gt': True, 'time_index': int(ix[0])}))
        for scope in ['gt', 'pred']:
            matches += retrieval(fs, scope, cid, 'sameblue')
        for method in ['position', 'anchor', 'memory']:
            gate = selected['tracking_gates'][method]
            r = track(fs, selected['representation'], method, appearance_gate=gate, position_gate=gate)
            r['clip'] = cid
            tracking.append(r)
            save('tracks/external_' + cid + '_' + method + '.json', r)
        for mode in ['anchor', 'queue']:
            props.append(propagation(fs, lambda frame: capture['hidden'][frame['time_index']].float().reshape(-1,5376).numpy(),
                                     norm, selected['representation'], mode, cid))
        sheet(fs, next(t for t in tracking if t['clip'] == cid and t['method'] == 'memory'), cid, cid + '_external.png')
        print('EXTERNAL COMPLETE', cid, flush=True)
    summary = summarize_retrieval(matches)
    tracksummary = [{'method': m, **aggregate_tracks([t for t in tracking if t['method'] == m])} for m in ['position','anchor','memory']]
    save('external_results.json', {'summary': summary, 'matches': matches, 'tracking': tracksummary, 'propagation': props})
    lines = ['# 同色人物交换左右位置：独立小样本', '',
             '两段来自新增 60 段的留出视频，各 5 帧。先看原视频确认发生交换，再标注和运行冻结模型；没有用其成绩改模型、特征选择或门限。它是定向压力测试，不是随机抽样的总体准确率。', '',
             'ID 按可见的头发、面部和动作连续性人工指定，SAM 辅助区域经过本轮模型视觉检查，仍待用户抽样审核。办公室 ID1 是戴眼镜卷发男子，ID2 是扎发女子；车库 ID1 是深发有胡须男子，ID2 是较浅发男子。两人的上衣各自同色。', '',
             '## 对应能力', '',
             '正确记分／可匹配数／应评数：并列第一分摊记分；预测区域必须在源和目标都与人物 IoU>0.5，缺失仍留在应评分母。', '',
             '| 区域 | 表示 | 近邻采样帧 | 首末帧 |', '|---|---|---:|---:|']
    for scope in ['gt', 'pred']:
        for rep in REPS:
            cells = []
            for interval in ['adjacent', 'first_last']:
                r = next(r for r in summary if r['scene']=='all' and r['scope']==scope and r['representation']==rep and r['interval']==interval)
                cells.append(f'{r["credit"]:g}/{r["usable"]}/{r["expected"]}')
            lines.append(f'| {"标注" if scope=="gt" else "预测"} | {NAMES[rep]} | ' + ' | '.join(cells) + ' |')
    lines += ['', '## 轨迹身份', '', '| 方法 | IDTP | IDFP | IDFN | 采样帧 IDF1 | ID 切换／机会 |', '|---|---:|---:|---:|---:|---:|']
    for r in tracksummary:
        lines.append(f'| {NAMES[r["method"]]} | {r["idtp"]} | {r["idfp"]} | {r["idfn"]} | {pct(r["idf1"])} | {r["switches"]}/{r["switch_opportunities"]} |')
    for cid in BOXES:
        lines += ['', f'## {cid}', '',
                  '下图左列原图、右列辅助标注。红色 ID1、蓝色 ID2 从首帧到末帧保持同一身份。', '',
                  f'![标注审核](figures/{cid}_annotation.png)', '',
                  '下图从左到右：原图、标注、逐帧实例、记忆轨迹、VDM 式传播。记忆颜色只按整段一次匹配对齐，未逐帧换色；数字是实际 track ID。', '',
                  f'![冻结模型测试](figures/{cid}_external.png)', '']
    lines += ['## 限制', '', '只有 2 段、20 个帧内人物实例，衣着同色但脸、发型、身材仍不同。不能据此证明跨视频身份识别，也没有真实长时间完全遮挡。本次不重新调参以追求更好的新测试结果。', '',
              '[返回主报告](FINDINGS_ZH.md) · [逐查询结果](external_results.json) · [标注与来源](external_annotations.json)']
    (HOME / 'EXTERNAL_CROSSING_ZH.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['annotate','evaluate'])
    args = p.parse_args()
    torch.set_num_threads(4)
    annotate() if args.mode == 'annotate' else evaluate()
