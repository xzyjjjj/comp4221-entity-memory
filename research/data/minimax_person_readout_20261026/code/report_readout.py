from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path('@ROOT@/data/minimax_person_readout_20261026')
DATA = Path('@ROOT@/data/minimax_people_transfer_20261025')


def shade(image, mask, color):
    array = np.array(image).copy()
    array[mask] = (.5 * array[mask] + .5 * np.array(color)).astype(np.uint8)
    return Image.fromarray(array)


def report():
    rows = json.loads((ROOT / 'frames.json').read_text())
    folds = json.loads((ROOT / 'splits.json').read_text())
    runs = {}
    for path in sorted((ROOT / 'runs').glob('*/*/metrics.json')):
        if (path.parent / 'complete.json').exists():
            r = json.loads(path.read_text())
            runs[r['fold'], r['mode']] = r
    def pct(x):
        return '-' if x is None else f'{100 * x:.2f}%'
    lines = ['# 从 activation 自动读取人物区域', '', f'已完成 {len(runs)}/10 组实验。未做 128 维实验；新生成的 60 段视频未进入本轮训练或调参。', '',
             '## 任务与数据', '',
             '输入整帧的 block24 / step48 activation，不输入人物掩码、人物位置或衣着类别。输出人物／背景概率图；这不是人物身份匹配实验。', '',
             '既有 118 段、590 帧按完整视频划分：78 段训练（390 帧）、20 段验证（100 帧）、20 段测试（100 帧），每个场景在验证和测试中各有 4 段。同一视频不跨集合。已有视频此前做过诊断，因此本批测试不称为完全盲测；新一批视频留作独立外部测试。', '',
             '小网络为 5376→32→16，隐藏层用 GELU。每个 32×32 token 输出 4×4 个子格概率，即每个子格对应原图 8×8 像素。标注只用于训练损失和评估；忽略区域不计入损失或指标。', '',
             'raw 使用原始 activation；frame_centered 先减该帧全部 1008 个 token 的平均向量。两者随后分别使用本折训练集拟合的逐维均值和标准差进行标准化，网络、初始化种子、数据划分和优化设置相同。', '',
             '验证集加权 BCE 最低的轮次保存为模型；最多 40 轮，连续 6 轮未改善停止。人物阈值固定为 0.5，不根据测试集调整。', '',
             '## 百分比的含义', '',
             '- 人物 IoU = 预测与标注人物区域的交集面积 ÷ 并集面积。',
             '- 人物召回率 = 正确标成人物的像素数 ÷ 标注人物像素数，反映漏检。',
             '- 人物精确率 = 正确标成人物的像素数 ÷ 预测人物像素数，反映误报；没有任何人物预测时该项未定义。',
             '- 无人误报面积 = 无人视频里被预测成人物的像素数 ÷ 有效画面像素数，越小越好。',
             '- 每段视频先合计其 5 帧的像素计数，再算指标，最后对视频等权平均。前三项在有标注人物的视频上统计；无人项只统计无标注人物且无忽略区域的干净负样本。未定义项不参与该项平均，完整分子分母见每段视频的 counts。', '',
             '## 测试结果', '',
             '| 实验 | 输入 | 人物视频数 | 干净无人视频数 | 人物 IoU | 召回率 | 精确率 | 无人误报面积 | 最佳轮次 |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for fold in folds:
        for mode in ['raw', 'frame_centered']:
            run = runs.get((fold, mode))
            if not run:
                continue
            s = run['summary'][0]
            lines.append(f'| {fold} | {mode} | {s["person_videos"]} | {s["clean_negative_videos"]} | '
                         + ' | '.join(pct(s[k]) for k in ['person_iou', 'person_recall', 'person_precision', 'empty_false_positive_area'])
                         + f' | {run["best_epoch"]} |')
    if len(runs) == 10:
        raw = runs['standard', 'raw']['summary'][0]
        centered = runs['standard', 'frame_centered']['summary'][0]
        held = runs['leave_table', 'raw']['summary'][0]
        findings = ['## 首轮发现', '',
                    f'**在现有生成视频上，已经能不借助人物掩码输入而读出人物区域。** 标准测试中，原始输入的人物 IoU 为 {pct(raw["person_iou"])}、召回率为 {pct(raw["person_recall"])}、精确率为 {pct(raw["person_precision"])}；前景指标对 16 段有人测试视频等权平均，另 4 段干净无人视频的误报面积均值为 {pct(raw["empty_false_positive_area"])}。指标是像素区域重叠，不是找对人物身份的比例。', '',
                    f'**此前的减均值匹配优势没有直接转化为这轮分割提升。** 标准测试的中心化输入 IoU 为 {pct(centered["person_iou"])}。这是学习一个监督读出头的任务，与此前固定人物向量的余弦最近邻任务不同。', '',
                    f'**跨场景仍有缺口。** 完全不使用围桌视频训练和验证时，原始输入在全部 24 段围桌视频上的人物 IoU 为 {pct(held["person_iou"])}，召回率为 {pct(held["person_recall"])}。这提示桌边遮挡和姿态仍需新数据验证，不能仅凭这批数据宣称任意场景都可识别人。标准测试与留出场景测试的视频集合不同，不能把两者差值直接解释为单一因素的因果影响。', '',
                    '这里只跑了固定划分、固定初始化的一轮基线，没有多随机种子的稳定性结论。新生成的 60 段仍不参与本轮训练和模型选择。', '']
        if all(runs[f, 'raw']['summary'][0]['person_iou'] > runs[f, 'frame_centered']['summary'][0]['person_iou'] for f in folds):
            findings.insert(-2, '本轮 5 个固定实验设置中，原始输入的人物 IoU 均高于全帧中心化输入；这是本轮观察，不是对所有模型或数据的通用结论。')
        lines[4:4] = findings
    lines += ['', 'standard 是同类场景内的未见视频测试。leave_park、leave_table、leave_occlusion、leave_sameblue 分别将对应场景的所有视频排除在训练和验证之外；测试该场景全部视频，并加入固定 4 段无人测试视频。各折训练数据量不同，不能把它们当作仅更换背景的严格因果实验。', '',
              '## 原图上的预测', '',
              '每行对应一个关键帧；四列依次为原图、人物标注（绿色）、raw 预测（蓝色）、frame_centered 预测（蓝色）。蓝色覆盖模型预测的人物区域，不区分人物身份或衣服颜色；白色斜线是评估忽略区域。只有两种输入的对应实验都完成后才生成对照图。', '']
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 18)
    for fold, split in folds.items():
        if not all((fold, mode) in runs for mode in ['raw', 'frame_centered']):
            continue
        probs = {}
        for mode in ['raw', 'frame_centered']:
            with np.load(ROOT / 'runs' / fold / mode / 'test_probabilities.npz') as data:
                probs[mode] = {int(i): p for i, p in zip(data['frame_indices'], data['probabilities'])}
        folder = ROOT / 'figures' / fold
        folder.mkdir(parents=True, exist_ok=True)
        for cid in split['test']:
            output = folder / f'{cid}.png'
            if output.exists():
                continue
            frames = [r for r in rows if r['clip'] == cid]
            canvas = Image.new('RGB', (1792, 286 * len(frames)), 'white')
            draw = ImageDraw.Draw(canvas)
            for j, row in enumerate(frames):
                frame = row['frame']
                image = Image.open(DATA / 'clips' / cid / 'frames' / f'f{frame:03d}.png').convert('RGB')
                truth = np.array(Image.open(DATA / 'annotations/labels' / cid / f'f{frame:03d}_person.png'))
                images = [image, shade(image, truth == 1, (25, 235, 90))]
                for mode in ['raw', 'frame_centered']:
                    pred = probs[mode][row['index']].reshape(24, 42, 4, 4).transpose(0, 2, 1, 3).reshape(96, 168) >= .5
                    images.append(shade(image, pred.repeat(8, 0).repeat(8, 1), (35, 120, 255)))
                for k, (name, pic) in enumerate(zip(['source', 'truth', 'raw', 'frame_centered'], images)):
                    if k:
                        a = np.array(pic)
                        yy, xx = np.indices(truth.shape)
                        a[(truth == 255) & ((yy + xx) % 18 < 4)] = 245
                        pic = Image.fromarray(a)
                    draw.text((k * 448 + 6, j * 286 + 4), f'f{frame:03d} {name}', font=font, fill='black')
                    canvas.paste(pic.resize((448, 256)), (k * 448, j * 286 + 28))
            canvas.save(output)
        lines += [f'### {fold}', '', '| 视频 | 场景 | raw 人物 IoU | 中心化人物 IoU | raw 无人误报面积 | 中心化无人误报面积 | 对照图 |', '|---|---|---:|---:|---:|---:|---|']
        maps = {mode: {v['clip']: v for v in runs[fold, mode]['videos']} for mode in ['raw', 'frame_centered']}
        examples = {}
        for cid in sorted(split['test']):
            v = maps['raw'][cid]
            examples.setdefault(v['scene'], cid)
            other = maps['frame_centered'][cid]
            ious = [pct(x['iou']) if x['has_person'] else '-' for x in [v, other]]
            fps = [pct(x['false_positive_area']) if x['clean_negative'] else '-' for x in [v, other]]
            lines.append(f'| {cid} | {v["scene"]} | ' + ' | '.join(ious + fps) + f' | [查看](figures/{fold}/{cid}.png) |')
        for scene, cid in examples.items():
            lines += ['', f'固定按视频编号选取的 {scene} 示例：{cid}。', '', f'![{fold} {scene} 原图与人物预测](figures/{fold}/{cid}.png)', '']
    lines += ['## 配置与可复核数据', '', '[固定数据划分](splits.json) · [训练配置](protocol.json) · [特征和标签对齐验证](cache_ready.json)', '',
              '每组 runs/<实验>/<输入>/ 下保存 best.pt、history.json、metrics.json 和 test_probabilities.npz。metrics.json 中 counts 的顺序为 TP、FP、FN、TN。', '',
              '此实验验证固定层和去噪步骤的前景读取能力，不能直接推出任意 activation 或任意场景都能识别人，也不验证跨视频身份识别。', '']
    temp = ROOT / 'FINDINGS_ZH.md.tmp'
    temp.write_text('\n'.join(lines), encoding='utf-8')
    temp.replace(ROOT / 'FINDINGS_ZH.md')
    from publish_home import publish_training
    publish_training()


if __name__ == '__main__':
    report()
