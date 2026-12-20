from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path('@ROOT@/data/minimax_instance_branch_20261026')
HOME = Path('@ROOT@/src/minimax_instance_branch_20261026')
DATA = Path('@ROOT@/data/minimax_people_transfer_20261025')
PALETTE = np.array([[145, 145, 145], [245, 55, 55], [35, 120, 255], [245, 205, 35],
                    [190, 65, 220], [30, 220, 210], [235, 140, 35], [100, 220, 80]], np.uint8)


def colorize(image, labels, mapping, ignore):
    image = np.array(image).copy()
    for pid in np.unique(labels):
        if pid == 0:
            continue
        key = mapping.get(str(int(pid)), mapping.get(int(pid), 0))
        color = PALETTE[key % len(PALETTE)]
        selected = labels == pid
        image[selected] = (.42 * image[selected] + .58 * color).astype(np.uint8)
    yy, xx = np.indices(ignore.shape)
    image[ignore & ((yy + xx) % 18 < 4)] = 245
    result = Image.fromarray(image)
    draw = ImageDraw.Draw(result)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 30)
    for pid in np.unique(labels):
        if pid == 0:
            continue
        ys, xs = np.where(labels == pid)
        center = np.array([ys.mean(), xs.mean()])
        nearest = np.argmin((ys - center[0]) ** 2 + (xs - center[1]) ** 2)
        draw.text((int(xs[nearest]), int(ys[nearest])), str(int(pid)), font=font,
                  fill='white', stroke_width=3, stroke_fill='black', anchor='mm')
    return result


def report(render=True):
    metrics = json.loads((ROOT / 'metrics.json').read_text())
    protocol = json.loads((ROOT / 'protocol.json').read_text())
    selection = json.loads((ROOT / 'selection.json').read_text())
    coverage = json.loads((ROOT / 'targets_ready.json').read_text())
    ready = json.loads((ROOT / 'embeddings_ready.json').read_text())
    summary, rows = metrics['summary'], metrics['frames']
    def get(scope, method, scene='all'):
        return next(s for s in summary if (s['scope'], s['method'], s['scene']) == (scope, method, scene))
    def pct(x):
        return '-' if x is None else f'{100 * x:.2f}%'
    def counts(a, b):
        return '-' if b == 0 else f'{a}/{b}'
    cc, emb = get('end_to_end', 'connected'), get('end_to_end', 'embedding')
    occ, oemb = get('annotated_foreground', 'connected'), get('annotated_foreground', 'embedding')
    (HOME / 'figures').mkdir(exist_ok=True)
    link = HOME / 'data'
    if not link.exists() and not link.is_symlink():
        link.symlink_to(ROOT, target_is_directory=True)
    lines = ['# 单帧人物实例分支：第一轮结果', '',
             f'冻结原人物／背景网络，新增独立 8 维实例向量分支。使用既有 78 段训练、20 段验证、20 段测试，测试共 100 帧；新生成的视频没有参与。GPU 9 训练，GPU 0–7 的生成任务不受影响。', '',
             '## 主要结果', '',
             f'使用实际预测前景时，连通区域基线的实例 PQ 为 **{pct(cc["pq"])}**，新增实例分支为 **{pct(emb["pq"])}**。正确匹配的帧内人物实例分别为 **{cc["tp"]}/{cc["gt_instances"]}** 与 **{emb["tp"]}/{emb["gt_instances"]}**；同一个人在 5 帧中会计作 5 次实例，不是跨视频身份数量。', '',
             f'在近邻人物对上，合并错误分别为 **{counts(cc["adjacent_merged_pairs"], cc["adjacent_pairs"])}** 与 **{counts(emb["adjacent_merged_pairs"], emb["adjacent_pairs"])}**。这是下面定义的区域覆盖诊断，不能单独代替实例召回率；漏掉人物也可能让合并错误看起来很低。', '',
             f'换成标注前景辅助诊断时，两种方法的 PQ 分别为 **{pct(occ["pq"])}** 与 **{pct(oemb["pq"])}**。这组使用了标注人物区域，只用于定位错误，不是完整系统成绩。', '',
             '## 网络与训练', '',
             '新分支直接读取原始 5376 维 activation，沿用前景模型的训练集标准化：Linear(5376,32) → GELU → Linear(32,128)，共有 176,288 个参数。输出 128 个数是 16 个空间子格各 8 维，不是一个 128 维人物向量。每个子格对应原图 8×8 像素。', '',
             '前景网络完全冻结，其阈值保持 0.5。新分支的损失让同一个人的向量靠近本人的均值，让不同人的均值相距至少 3，并用小权重约束向量尺度。人物内部允许半径 0.5 的变化。同帧人物等权、帧等权；每个人每次最多随机取 128 个纯子格。', '',
             '纯子格定义：64 个像素中至少 48 个属于该人物，其他人物和忽略像素分别至多 3 个。每人至少 8 个纯子格才参与实例损失。不同视频的同名 ID 不视为同一人，不加入跨帧身份一致性损失。', '',
             f'共检查 {coverage["instances"]} 个“帧×人物”标注，其中 {coverage["loss_ineligible_instances"]} 个不满足纯子格数量要求，仅从损失中排除；评估仍保留全部标注人物。检查点由验证集实例损失选择，最佳为第 {ready["best_epoch"]} 轮。', '',
             '## 自动分组与对照', '',
             '基线：对冻结前景预测做 8 邻域连通区域分组。新方法：对预测前景位置的 8 维向量做 scikit-learn Mean Shift 聚类。两者都不输入标注人数，不强制一对一分组。', '',
             'Mean Shift 每帧最多使用 1024 个确定性随机采样的前景子格拟合，最多 64 个初始种子，再给所有前景子格分组。带宽候选为 0.5、0.75、1.0、1.25、1.5；小区域过滤候选为 4、16、64 个子格。只按验证集实际前景流程的 PQ 选参数，测试集和标注前景诊断均不重新选择。', '',
             '| 方法 | 验证集选定带宽 | 最小区域子格数 | 验证集 PQ |', '|---|---:|---:|---:|']
    for method, name in [('connected', '连通区域'), ('embedding', '实例分支')]:
        config = selection['chosen'][method]
        lines.append(f'| {name} | {config["bandwidth"] if config["bandwidth"] is not None else "不适用"} | {config["min_cells"]} | {pct(config["pq"])} |')
    lines += ['', '## 指标怎么读', '',
              '- 正确匹配：预测实例与标注实例做一对一最大 IoU 匹配，IoU 必须严格大于 0.5。未匹配预测计 FP，未匹配标注计 FN。',
              '- PQ = 正确匹配实例的 IoU 总和 ÷ (TP + 0.5×FP + 0.5×FN)。同时衡量分组数量和区域准确度，越高越好，不是人物检测正确率。',
              '- 实例召回 = TP ÷ 标注实例数；实例精确率 = TP ÷ 预测实例数。',
              '- 合并人物对：同一个预测实例覆盖了两个人各自可见面积的至少 20%。分母为逐帧所有标注人物对。',
              '- 拆分人物：至少两个预测实例分别覆盖了同一个人至少 20% 的可见面积。分母为逐帧标注人物实例数。',
              '- 近邻人物对：两人的标注在 8 像素网格上的占据位置距离不超过 2 格，约 16 像素；这只是相邻程度的近似定义。',
              '- 这些指标合计测试帧中的实例匹配项，**不是前景报告中的按视频等权平均像素 IoU**。交集、并集使用原图像素计数，忽略区不参与。完全落在忽略区的预测不计 FP。', '',
              '### 完整流程：使用预测前景', '',
              '| 场景 | 方法 | PQ | 正确匹配／标注实例 | 未匹配预测 FP | 合并人物对／全部人物对 | 拆分人物／标注实例 |',
              '|---|---|---:|---:|---:|---:|---:|']
    for scene in ['all', 'table', 'sameblue', 'park', 'occlusion']:
        for method, name in [('connected', '连通区域'), ('embedding', '实例分支')]:
            s = get('end_to_end', method, scene)
            lines.append(f'| {scene} | {name} | {pct(s["pq"])} | {s["tp"]}/{s["gt_instances"]} | {s["fp"]} | '
                         f'{counts(s["merged_pairs"],s["gt_pairs"])} | {counts(s["split_people"],s["gt_instances"])} |')
    lines += ['', f'按标注统计，没有可见人物的测试帧共有 {cc["empty_frames"]} 帧（20 帧无人场景，另有 1 帧遮挡场景）。连通区域产生 {cc["false_instances_in_empty"]} 个误报实例；新分支产生 {emb["false_instances_in_empty"]} 个。这里计的是错误分组的数量，不是错误涂色面积。', '',
              '### 辅助诊断：使用标注前景', '',
              '标注前景将每个 8×8 子格中至少 32 个像素属于人物的位置保留下来，因此仍有网格量化误差。仅替换前景掩码，聚类看不到人物 ID，参数也不重新调优。', '',
              '| 方法 | PQ | 正确匹配／标注实例 | 未匹配预测 FP | 合并人物对／全部人物对 | 拆分人物／标注实例 |', '|---|---:|---:|---:|---:|---:|']
    for s, name in [(occ, '连通区域'), (oemb, '实例分支')]:
        lines.append(f'| {name} | {pct(s["pq"])} | {s["tp"]}/{s["gt_instances"]} | {s["fp"]} | '
                     f'{counts(s["merged_pairs"],s["gt_pairs"])} | {counts(s["split_people"],s["gt_instances"])} |')
    lines += ['', '## 人物区域着色图', '',
              '主图每行是一帧，四列依次为原图、实例标注、连通区域结果、新实例分支结果。红／蓝／黄等颜色表示不同人物实例，不表示衣着类别。白色斜线为忽略区。', '',
              '**仅在展示阶段**，预测区域按与标注的最大 IoU 一对一匹配对齐颜色，便于比较；未匹配预测为灰色。数字是各列各帧自己的区域编号，灰色区域也用不同数字区分。这个对齐不参与分组或推理。同一编号覆盖两个人表示可能合并；一个人被分到多个编号表示可能拆分。编号不保证跨列或跨帧一致，更不代表真实身份。', '',
              '辅助图三列为标注、标注前景上的连通区域、标注前景上的实例分支；它不能当作自动识别效果。', '',
              '| 测试视频 | 场景 | 完整流程 | 标注前景辅助诊断 |', '|---|---|---|---|']
    lookup = {(r['index'], r['scope'], r['method']): r for r in rows}
    frame_rows = {r['index']: r for r in rows}
    test_ids = protocol['split']['test']
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 18)
    examples = {}
    for cid in sorted(test_ids):
        frames = sorted([r for r in frame_rows.values() if r['clip'] == cid], key=lambda r: r['frame'])
        scene = frames[0]['scene']
        examples.setdefault(scene, cid)
        for scope in ['end_to_end', 'annotated_foreground']:
            if not render:
                assert (HOME / 'figures' / f'{cid}_{scope}.png').exists()
                continue
            columns = ['source', 'truth', 'connected', 'embedding'] if scope == 'end_to_end' else ['truth', 'connected', 'embedding']
            sheet = Image.new('RGB', (448 * len(columns), 286 * len(frames)), 'white')
            draw = ImageDraw.Draw(sheet)
            for j, row in enumerate(frames):
                frame, index = row['frame'], row['index']
                image = Image.open(DATA / 'clips' / cid / 'frames' / f'f{frame:03d}.png').convert('RGB')
                gt = np.array(Image.open(DATA / 'annotations/labels' / cid / f'f{frame:03d}_instance.png'))
                ignored = gt == 65535
                gt = np.where(ignored, 0, gt)
                predictions = np.load(ROOT / 'predictions' / f'{index:03d}.npz')
                for k, column in enumerate(columns):
                    if column == 'source':
                        pic = image
                    elif column == 'truth':
                        pic = colorize(image, gt, {int(v): int(v) for v in np.unique(gt)}, ignored)
                    else:
                        labels = predictions[scope + '_' + column].repeat(8, 0).repeat(8, 1)
                        pic = colorize(image, labels, lookup[index, scope, column]['display_assignment'], ignored)
                    draw.text((k * 448 + 6, j * 286 + 4), f'f{frame:03d} {column}', fill='black', font=font)
                    sheet.paste(pic.resize((448, 256)), (k * 448, j * 286 + 28))
            sheet.save(HOME / 'figures' / f'{cid}_{scope}.png')
        lines.append(f'| {cid} | {scene} | [查看](figures/{cid}_end_to_end.png) | [查看](figures/{cid}_annotated_foreground.png) |')
    for scene in ['table', 'sameblue', 'park', 'occlusion']:
        cid = examples[scene]
        lines += ['', f'### {scene} 固定示例', '', f'按测试视频编号选取首个示例：{cid}，未按效果挑选。', '',
                  f'![{cid} 预测实例着色](figures/{cid}_end_to_end.png)', '']
    lines += ['## 如何理解这次改善', '',
              '实例分支在这组测试中减少了把多个人并为一个区域的错误，说明这种小网络有能力从 activation 中读出部分帧内人物差异。围桌场景仍留下 7 对合并错误，尚未解决所有相邻人物。', '',
              '改善并不覆盖所有场景：公园完整流程 PQ 从 74.37% 降到 72.49%，同色衣着场景也出现 2 个人被拆分。因此不能仅凭合并次数下降，就认为模型已稳定识别任意人物。', '',
              '使用标注前景后，新分支 PQ 达到 86.36%，高于实际预测前景的 72.01%；这提示前景区域错误也会限制最终效果。两组都使用同一聚类参数，但聚类输入区域变化也可能改变分组，差值不能全部归因于前景像素误差。', '',
              '## 边界与结果文件', '',
              '本轮只检查固定层、固定去噪步骤、一个随机种子和既有标准划分。训练帧大多只有两三个人，位置与衣着线索仍可能被利用；不能把单帧分组解释成跨帧或跨视频身份识别。', '',
              '既有前景模型的版本来自前轮实验选择，所以这不是全新的盲测；本轮实例检查点与聚类参数均只使用训练和验证数据选择。', '',
              '[配置与划分](protocol.json) · [验证集参数搜索](validation_grid.json) · [选定参数](selection.json) · [逐帧指标与匹配](metrics.json) · [训练记录](history.json) · [验证记录](validation.json)', '',
              '报告和配套图片实际存放在 home。较大的实例向量、预测网格、模型权重在 [data 目录](data)。', '']
    (HOME / 'FINDINGS_ZH.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    report()
