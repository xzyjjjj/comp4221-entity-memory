from collections import defaultdict
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import HOME, OUT, DATA, READOUT, CAR, REPS

FONT_PATH = '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
FONT = ImageFont.truetype(FONT_PATH, 18)
fontManager.addfont(FONT_PATH)
PLOT_FONT = FontProperties(family=['DejaVu Sans', 'Droid Sans Fallback'])
ASCII_PATH = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
COLORS = np.array([[140, 140, 140], [245, 55, 55], [35, 120, 255], [245, 205, 35],
                   [190, 65, 220], [30, 210, 180], [230, 130, 35], [100, 210, 80]], dtype=np.uint8)
NAMES = {'raw': '原始 activation', 'frame_centered': '减当前帧均值', 'standardized': '训练集标准化',
         'embedding8': '当前 8 维分支', 'rgb_hist': 'RGB 颜色直方图', 'position': '仅二维位置',
         'anchor': '首个观测锚点', 'memory': '锚点＋近期记忆', 'queue': '首帧＋近期传播'}


def load(name):
    return json.loads((HOME / name).read_text())


def pct(value):
    return '-' if value is None else f'{value * 100:.2f}%'


def mixed_text(draw, xy, text, size=18):
    x, y = xy
    for char in text:
        font = ImageFont.truetype(ASCII_PATH if ord(char) < 128 else FONT_PATH, size)
        draw.text((x, y), char, font=font, fill='black')
        x += draw.textlength(char, font=font)


def overlay(source, labels, mapping=None):
    image = np.array(source).copy()
    if labels.shape != image.shape[:2]:
        labels = np.array(Image.fromarray(labels.astype(np.int32)).resize(source.size, Image.Resampling.NEAREST))
    mapping = mapping or {int(i): int(i) for i in np.unique(labels)}
    for pid in np.unique(labels):
        if pid in [0, 65535]:
            continue
        color_id = mapping.get(str(int(pid)), mapping.get(int(pid), 0))
        selected = labels == pid
        image[selected] = (.45 * image[selected] + .55 * COLORS[color_id % len(COLORS)]).astype(np.uint8)
    result = Image.fromarray(image)
    draw = ImageDraw.Draw(result)
    font = ImageFont.truetype(ASCII_PATH, 32)
    for pid in np.unique(labels):
        if pid in [0, 65535]:
            continue
        ys, xs = np.where(labels == pid)
        k = np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2)
        draw.text((int(xs[k]), int(ys[k])), str(int(pid)), font=font, fill='white',
                  stroke_width=3, stroke_fill='black', anchor='mm')
    return result


def tracked_grid(pred, row):
    labels = np.zeros_like(pred)
    for o in row['observations']:
        labels[pred == o['local_id']] = o['track_id']
    return labels


def sheet(frames, tracker, prefix, output, car=False):
    columns = ['原图', '人物标注', '逐帧实例预测', '人物记忆 ID', 'VDM 式传播 ID']
    width, row_height = 448, 286
    canvas = Image.new('RGB', (width * len(columns), row_height * len(frames)), 'white')
    draw = ImageDraw.Draw(canvas)
    tr = {f['frame']: f for f in tracker['frames']}
    for row_index, f in enumerate(frames):
        source = Image.open(f['source']).convert('RGB')
        arrays = np.load(OUT / 'frames' / (f['key'] + '.npz'))
        gt = np.array(Image.open(f['gt_path'])) if f['has_gt'] else np.zeros((768, 1344), np.uint16)
        pred = arrays['pred']
        track_grid = tracked_grid(pred, tr[f['frame']])
        prop_path = OUT / 'propagation' / f'{prefix}_queue_{f["key"]}.npy'
        prop = np.load(prop_path) if prop_path.exists() else gt
        pictures = [source, overlay(source, gt), overlay(source, pred),
                    overlay(source, track_grid, tracker['display_mapping_once_per_video']), overlay(source, prop)]
        if car:
            door = pictures[0].copy()
            dd = ImageDraw.Draw(door)
            for name, point in [('近侧前门参考', (.67, .58)), ('近侧后门参考', (.45, .55))]:
                x, y = int(point[0] * 1344), int(point[1] * 768)
                dd.ellipse((x-9, y-9, x+9, y+9), fill='white', outline='black', width=3)
                dd.text((x-90, y+12), name, font=ImageFont.truetype(FONT_PATH, 25), fill='white', stroke_fill='black', stroke_width=2)
            pictures[0] = door
        for col, (title, pic) in enumerate(zip(columns, pictures)):
            frame_name = f's{f["segment"]} f{f["local_frame"]:03d}' if car else f'f{f["frame"]:03d}'
            mixed_text(draw, (col * width + 4, row_index * row_height + 3), f'{frame_name} {title}')
            canvas.paste(pic.resize((448, 256)), (col * width, row_index * row_height + 28))
    canvas.save(HOME / 'figures' / output)


def trajectory(car):
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    track = next(r for r in car['tracks'] if r['method'] == 'memory')
    tids = sorted({o['track_id'] for f in track['frames'] for o in f['observations']})
    for tid in tids:
        color_id = track['display_mapping_once_per_video'].get(str(tid), 0)
        color = COLORS[color_id % len(COLORS)] / 255
        times, xs, ys = [], [], []
        for f in track['frames']:
            o = next((o for o in f['observations'] if o['track_id'] == tid), None)
            times.append(f['time'])
            xs.append(o['center'][0] if o else np.nan)
            ys.append(o['center'][1] if o else np.nan)
        axes[0].plot(times, xs, '.-', color=color, label=f'T{tid}', linewidth=1, markersize=3)
        axes[1].plot(times, ys, '.-', color=color, linewidth=1, markersize=3)
    for ax, label in zip(axes, ['预测区域中心 x / 图像宽', '预测区域中心 y / 图像高']):
        ax.set_ylim(0, 1)
        ax.set_ylabel(label, fontproperties=PLOT_FONT)
        ax.axvline(8, color='black', linestyle='--')
        ax.grid(alpha=.25)
    axes[0].set_title('车辆案例：预测轨迹；缺失处断线，8 秒处为两次生成的边界', fontproperties=PLOT_FONT)
    axes[0].legend(ncol=min(10, max(1, len(tids))), fontsize=8)
    axes[1].set_xlabel('拼接展示时间 / 秒（不是连续生成状态）', fontproperties=PLOT_FONT)
    fig.tight_layout()
    fig.savefig(HOME / 'figures/car_trajectory.png', dpi=160)
    plt.close(fig)


def report():
    retrieval = load('retrieval.json')
    tracking = load('tracking.json')
    propagation = load('propagation.json')
    selection = load('selection.json')
    car = load('car_results.json')
    protocol = load('protocol.json')
    frame_meta = {r['index']: r for r in json.loads((READOUT / 'frames.json').read_text())}
    examples = {}
    for cid in sorted(protocol['split']['test']):
        fs = [load('frames/base_' + f'{i:03d}' + '.json') for i, r in frame_meta.items() if r['clip'] == cid]
        fs.sort(key=lambda f: f['frame'])
        examples.setdefault(fs[0]['scene'], cid)
        tracker = next(t for t in tracking['clips'] if t['clip'] == cid and t['method'] == 'memory')
        sheet(fs, tracker, cid, cid + '.png')
    sheet(car['sparse_frames'], next(t for t in car['tracks'] if t['method'] == 'memory'), 'car', 'car_keyframes.png', car=True)
    trajectory(car)
    def table(scope, scene='all'):
        lines = ['| 表示 | 近邻帧：正确记分／可匹配／应评 | 首末帧：正确记分／可匹配／应评 |', '|---|---:|---:|']
        for rep in REPS:
            values = []
            for interval in ['adjacent', 'first_last']:
                r = next((r for r in retrieval['test'] if r['scope'] == scope and r['scene'] == scene and r['interval'] == interval and r['representation'] == rep), None)
                values.append('-' if r is None else f'{r["credit"]:g} / {r["usable"]} / {r["expected"]}（全流程 {pct(r["end_to_end_accuracy"]) }）')
            lines.append('| ' + NAMES[rep] + ' | ' + ' | '.join(values) + ' |')
        return lines
    lines = ['# 人物跨帧读出、位置记忆与上车／下车案例', '',
             '日期：2026-10-27。使用冻结模型，没有新训练，也没有修改生成过程。', '',
             '## 先看结论', '',
             '在标注区域上，原始 activation 近邻帧匹配为 118/125，首末帧为 36/36；位置基线分别为 111/125、24/36。说明当前特征具备可利用的跨帧对应信息。RGB 近邻帧也达到 122/125，因此尚不能排除衣着外观捷径。', '',
             '使用同一套预测区域时，位置关联的采样帧 IDF1 为 75.00%，初始外观锚点为 87.21%，锚点加近期记忆为 85.47%。近期记忆的相邻可匹配 ID 切换较少（5 次对 7 次），但整体身份分数反而低于初始锚点：记忆更新可能累积错误，当前不能声称近期队列更好。', '',
             '这些是既有留出视频上的结果；两段新生成的同色交换位置视频另见 [独立交换位置检查](EXTERNAL_CROSSING_ZH.md)，其结果不用于重新选参数。', '',
             '## 本次做了什么', '',
             '1. 既有标准划分：20 段验证视频选择特征和关联门限，20 段测试视频评估，每段 5 帧。训练集 78 段没有重新训练。',
             '2. 标注区域与预测区域分开比较原始 activation、帧均值中心化、训练集标准化、当前 8 维分支，以及 RGB 和位置基线。',
             '3. 同一套冻结预测区域上，比较位置关联、初始外观锚点、锚点加近期记忆。',
             '4. 用首帧标注初始化 VDM 式特征传播，对照只有首帧与首帧加近期队列。',
             '5. 对旧上车／下车视频进行单独案例检查：两段分别生成，不能将跨段记忆称作模型自身记住了上车历史。', '',
             '新生成的 60 段视频已经全部通过技术检查，其中 2 段实际交换位置的视频另行标注并作冻结参数压力测试，其余尚未作身份评估；没有用新增数据训练或选参数。', '',
             '新增同色交换位置测试中，标注区域的原始 activation 首末帧仅对 2/4，帧中心化为 0/4；不能把它视作稳定身份编码。沿中间观测更新记忆时，20 个帧内人物实例上的 IDF1 为 92.31%，位置基线为 66.67%、首锚点为 56.41%。这说明连续观测可能弥补首末外观变化，但只有两段视频，仍需扩大独立验证。', '',
             '## 先看跨帧人物对应', '',
             '这里的“近邻帧”是相邻的已标注关键帧，短视频约间隔 1 秒、遮挡视频约间隔 2 秒，不是相隔 1/24 秒。首末帧是每段的第一张与最后一张标注。', '',
             '每个问题是：给定源帧人物 A 的区域向量，目标帧至少有两个可评人物，选出最相似者是不是 A。目标帧中 A 不可见的情况不进入这项闭集匹配，因此高分不能证明遮挡恢复。相同 ID 只在同一视频内有效。', '',
             '正确记分：最近邻选对得 1 分；并列第一时按并列数分摊，避免固定排序偏差。可匹配数：源和目标的人物区域都存在且候选足够的查询数。应评数：按标注本应能够比较的查询数。全流程比例=正确记分÷应评数；条件比例=正确记分÷可匹配数。', '',
             '### 使用标注人物区域：隔离区域读出错误', '', *table('gt'), '',
             '原始 activation 为人物可见像素在 32×32 token 上的覆盖面积加权均值；边界混合 token 保留，不是纯人物特征。帧中心化是在该向量上减去当前帧所有 token 的均值。标准化只用旧训练集统计量。8 维向量在 8×8 子格上加权平均。最小可评面积为 128 原图像素。', '',
             '除位置使用二维欧氏距离外，其余均使用余弦相似度；RGB 是按通道各 8 桶的颜色直方图，是外观颜色捷径的对照。逐查询分数和同人／最相似他人的差值保存在 [retrieval.json](retrieval.json)。', '',
             '### 使用预测人物区域：包含漏检、合并和拆分影响', '', *table('pred'), '',
             '预测区域使用上一轮已选定的实例分支和聚类参数。源／目标预测与对应标注必须 IoU>0.5 才能参与条件匹配；否则全流程记失败。候选中保留未匹配的预测区域，不能用真值事先删掉干扰。', '',
             '### 同色衣着场景', '', *table('gt', 'sameblue'), '',
             '同色不等于完全同外观；姿态、体型和位置仍可能构成捷径。没有实际左右交换的片段，不能据此证明位置不变性。', '',
             '## 显式人物记忆是否有帮助', '',
              '先看 [锚点与近期记忆的完整算法说明](ANCHOR_LOGIC_ZH.md)：包括保存哪个向量、匹配公式、更新条件、漏检处理，以及它与 VDM 首帧锚点的区别。', '',
             f'仅根据验证集选择的 activation 表示为 **{NAMES[selection["representation"]]}**。位置门限和外观距离门限分别按验证集全局 IDF1 选择，详见 [selection.json](selection.json)。', '',
             '| 方法 | IDTP | IDFP | IDFN | 采样帧 IDF1 | ID 切换／相邻可匹配机会 |', '|---|---:|---:|---:|---:|---:|']
    for r in tracking['summary']:
        lines.append(f'| {NAMES[r["method"]]} | {r["idtp"]} | {r["idfp"]} | {r["idfn"]} | {pct(r["idf1"])} | {r["switches"]}/{r["switch_opportunities"]} |')
    lines += ['', 'IDTP：整段视频只做一次“预测轨迹 ID ↔ 标注人物 ID”匹配后，身份与区域都对的帧内实例数。IDFP=预测实例总数−IDTP；IDFN=标注实例总数−IDTP；IDF1=2×IDTP÷(2×IDTP+IDFP+IDFN)。这里是 5 个采样帧上的分数，不是全帧跟踪基准。ID 切换只计连续两个采样帧均匹配成功的同人观测；跨漏检恢复不在这个切换分母内。', '',
              '位置基线按最近观测中心匹配。外观锚点保留每条轨迹首个预测区域的特征；近期记忆额外保留最近两次置信度≥0.75 的观测，使用最相似记忆，并加入 0.25 倍位置距离。三种方法都用 Hungarian 一对一匹配，未匹配观测建新轨迹。标准测试活动窗口 5 秒；车辆案例延长到 20 秒，作为事先定义的跨段持久记忆实验。', '',
              '每帧状态保存在 [tracks](tracks)，不可观测时 current_position=null，只保留 last_observed_center。这里没有声称预测到遮挡内部的坐标；没有把跳变轨迹强行平滑。位移大于图像归一化距离 0.2 只记候选，不视为已证实瞬移。', '',
              '实际的初始特征与最近两次可靠观测向量另存为 NPZ，每份轨迹 JSON 的 saved_memory 字段记录向量文件、轨迹归属和最后位置；见 [记忆保存与重放核验](memory_persistence.json)。这是外部读出记忆，尚未反馈给生成器。', '',
              '## VDM 式标签传播', '',
              '参考 [VDM 论文第 3.2.2 节](https://zpbao.github.io/files/vdm.pdf)，实现特征队列的简化对照，不是论文完整复现，也没有训练 TAPNet。首帧用标注初始化，后续不用标注或预测 mask 修正。32×32 token 的人物覆盖≥50%才赋人物 ID，其余为背景；忽略像素过多的首帧 token 不入队。', '',
              '当前 token 对记忆特征做余弦 top-5 检索，再按标签等权投票。queue 模式保存首帧及最近两帧投票置信度≥0.8 的特征；anchor 模式始终只看首帧。输出仍是 32 像素网格，比人物小网络的 8 像素输出粗，不能将差异全部解释为身份能力。', '',
              "### 我们实际怎样追踪：逐 token 传递人物标签\n\n这条分支的“追踪”是让同一个人物标签在各帧中持续落到对应区域上，输出每帧的 ID mask。它不先提取一个人物整体向量，也不使用小网络的预测 mask、人物中心 p、位置距离或 Hungarian 匹配；这些属于前面的“人物锚点＋近期记忆”分支。此处没有额外训练网络，也没有把结果反馈给生成器。\n\n#### 1. 每个空间 token 保留一份特征\n\n每个采样时刻使用第 24 层、第 48 去噪步的 activation，空间形状为 24×42，每个 token 是 5376 维向量，对应原图 32×32 像素。本轮采用验证集选定的帧均值中心化：每个 token 的向量减去当前帧全部 1008 个 token 的平均向量，然后各自做 L2 归一化。不是将一个人物的所有 token 合并成一个向量。\n\n令 h[t,u] 是时刻 t、空间格 u 的原始向量，实际检索特征为：\n\n```text\n帧均值 μ[t] = 当前帧 1008 个 h[t,u] 的平均\nx[t,u] = (h[t,u] − μ[t]) / max(||h[t,u] − μ[t]||₂, 1e−12)\n```\n\n#### 2. 用第一帧 GT 给 token 指定初始身份\n\n把第一帧 GT mask 投到 32×32 网格。每格共 1024 像素，若某个人物覆盖至少 512 像素，就赋该人物 ID；多个候选时选覆盖最大的一个，否则赋背景 ID=0。首帧有效标注像素少于 972 的格子不放入记忆，以排除忽略区域过多的格子。\n\n保存每个有效 token 的一对数据 **(归一化特征 x, 标签 y)**，构成固定首帧记忆 A。标签包括背景 0、人物 1、人物 2 等。这里明确使用第一帧 GT；不是模型自动识别出了这些身份。A 后续不修改。\n\n#### 3. 后续每个 token 独立检索并投票\n\n处理当前帧时，先组装可检索记忆 M：\n\n- anchor 模式：M 只有首帧记忆 A。\n- queue 模式：M 包含 A，以及最近两个已处理时刻保存的特征与预测标签。\n\n对当前 token u，与 M 中的每一个特征做点积。由于已归一化，点积就是余弦相似度。取相似度最高的 5 条记忆（不足 5 条时取全部），按其标签等权投票：\n\n```text\nN[u] = 与当前 x[t,u] 最相似的最多 5 条记忆\nvote[u,k] = N[u] 中标签等于 k 的条数 / N[u] 的条数\n预测标签 ŷ[t,u] = 得票最多的 k\n投票置信度 q[t,u] = 最大得票比例\n```\n\n例如检索标签为 [1,1,1,1,0]，当前 token 被标成人物 1，置信度为 4/5=0.8；[1,1,2,2,0] 中人物 1、2 并列，当前代码按最小标签 ID 选 1，置信度为 0.4。背景也参与竞争，并列时 0 优先。这是具体实现的排序规则，不是额外的身份判断。\n\n检索范围是整份记忆，没有空间邻域限制、运动预测、softmax 相似度加权或最低余弦相似度门限。不同当前 token 可以检索到同一条记忆，不要求一对一对应。因此它得到的是标签区域，不是每个像素的唯一运动轨迹。\n\n#### 4. 更新近期队列，不使用后续 GT 纠正\n\nqueue 模式只将当前帧 q≥0.8 的 token 的 **(当前特征, 当前预测标签)** 放入队列；正常 5 邻居时就是至少 4 票同意。人物和背景 token 都可入队。队列只保留最近两次处理的帧条目，加上始终保留的 A，供下一帧检索；不是将队列里的特征平均，也不是每个人只存两个向量。\n\n0.8 是邻居标签的一致程度，不是“身份正确的概率”。一致但错误的预测仍可能进入队列并扩散。低于 0.8 的 token 仍会输出获胜标签，只是不进入近期记忆；不会自动变成背景或未知。\n\n#### 5. 输出着色 mask，最后才用 GT 评分\n\n将 1008 个预测标签恢复为 24×42 网格，再重复扩展为 96×168 的保存格式；显示时按最近邻放大到原图。因此虽然保存网格为 8 像素一格，实际预测精度仍是 32×32 像素一块，没有生成新的边界细节。人物 1 的格子涂红、人物 2 涂蓝，标签直接继承首帧，不在后续逐帧重排。\n\n后续 GT 仅在输出完成后计算 IoU 和不可见时误涂面积，不进入投票或队列。图里第一行展示的是初始化 GT，不计入后续预测分数。\n\n#### 6. 本轮实际沿哪些时刻传播\n\n标准测试每段只处理 5 个标注采样时刻，因此“最近两帧”指最近两个处理时刻，并非视频里紧邻的两张原始帧。车辆案例处理 119 个名义时间采样，包含 8 张有草稿标注的时刻；activation 时间索引按实验的映射取用，不等同于原视频逐帧独立特征。\n\n车辆的上车、下车两段被按顺序交给同一次传播：只在上车段第一帧用 GT 初始化，下车段第一帧没有重新用 GT 初始化，也没有清空首帧记忆和近期队列。这是外部算法跨两次生成沿用标签，不能说明生成器自身记住了人物。\n\n**能力边界：** 它只能传播首帧已有的身份标签，不能为后来出现的人建立新身份；也没有显式遮挡状态。人完全不可见时，理想输出应转为背景，但当前仍可能在车身上投出人物标签。实际代码见 [run.py 的 propagation 函数](run.py)。\n\n",
              '| 模式 | 初始人物后续可见查询数 | 可见人物平均 IoU | 不可见查询数 | 不可见时误涂人物像素总数 |', '|---|---:|---:|---:|---:|']
    for mode in ['anchor', 'queue']:
        records = [s for r in propagation if r['mode'] == mode for f in r['frames'] for s in f['instances']]
        visible = [s['iou'] for s in records if s['visible_gt']]
        absent = [s['pred_area'] for s in records if not s['visible_gt']]
        lines.append(f'| {NAMES[mode]} | {len(visible)} | {pct(float(np.mean(visible)) if visible else None)} | {len(absent)} | {sum(absent)} |')
    lines += ['', '这组只跟踪首帧出现且保留在初始化标签中的人物，不具备发现后来新人物的完整能力。IoU 直接比较传播 ID 与该人物标注，不在每帧重排 ID。人物不可见时另计错误着色面积，避免只报告可见时表现。', '',
              '## 上车／下车案例', '',
              '使用旧的三人、两段各 8 秒车辆实验及其逐像素对齐的 activation。8 张可见人物标注仍是历史 SAM 辅助草稿，未新增声称为人工验收金标准；其余密集采样仅展示，不进行无标注的定量计分。', '',
              '**当前最直接的瓶颈是车辆场景的区域读出。** 8 张草稿标注共 15 个可见人物实例，冻结预测共 25 个区域，只有 4 个区域与人物达到 IoU>0.5。两张所有人已被车遮挡的帧仍分别预测出 2、3 个区域。因此图里的车身着色不能解释为隐藏人物的位置。', '',
              '车辆传播也不稳定：初始人物在后续标注中可见的 12 次查询，首帧锚点平均 IoU 为 39.03%，加入近期传播后降至 24.44%；9 次不可见查询仍分别误涂 16384、4096 个原图像素。可见准确度和不可见误报需要一起看。', '',
              '人工复核原视频关键帧：上车阶段红衣人物在近侧前门、蓝衣在近侧后门；下车阶段红衣出现在近侧后门、蓝衣在近侧前门。这里只把衣着角色连续性作为案例参照，不宣称跨两次生成证明了真实身份相同。灰衣人物远侧部分遮挡，门位事件不作为精确自动判定。', '',
              '原图白点是手工指定的粗略车门参照（前门 0.67,0.58；后门 0.45,0.55），只帮助读图，不参与模型匹配或自动事件判定。它不是随相机运动估计的车门几何。', '',
              '![车辆案例：原图、草稿标注、逐帧实例、人物记忆与传播](figures/car_keyframes.png)', '',
              '![车辆轨迹：当前观测位置，不补全遮挡区](figures/car_trajectory.png)', '',
              '### 跨两次生成的首末帧对应', '',
              '源为上车段 f000，目标为下车段 f191。此项使用标注区域，位置基线容易受到门位交换影响。仅一个旧案例，不能当作统计泛化结论。', '',
              '| 表示 | 正确记分／可匹配人物 |', '|---|---:|']
    for rep in REPS:
        r = next((r for r in car['retrieval'] if r['scope'] == 'gt' and r['scene'] == 'all' and r['interval'] == 'first_last' and r['representation'] == rep), None)
        if r:
            lines.append(f'| {NAMES[rep]} | {r["credit"]:g}/{r["usable"]} |')
    lines += ['', '车辆记忆和传播都可能保留错误匹配。尤其不能把车内纹理被着成人物，解释为“模型看到了隐藏的人”。本轮没有生成干预，没有证明人物门位交换已被修复。', '',
              '## 如何看着色图', '',
              '每张图从左到右：原图、标注、逐帧实例预测、人物记忆轨迹 ID、首帧加近期队列传播。每行按时间排序。', '',
              '传播列第一行展示用于初始化的完整标注，不是模型预测，也不计入传播成绩；实际传播使用其 32 像素多数标签。车辆轨迹曲线是预测区域的中心，其中包含车身误报，并非隐藏人物的真实轨迹。', '',
              '标注红／蓝／黄对应视频内人物 ID；逐帧实例列的颜色只是当前聚类编号，跨帧不保证一致。记忆列只按整段视频一次评估匹配对齐颜色，绝不逐帧重排，数字是实际 track ID；灰色为未匹配轨迹，数字仍能区分。传播列直接沿用首帧 ID。颜色对齐仅用于展示，不参与跟踪。', '',
              '| 测试视频 | 完整逐帧对照 |', '|---|---|']
    for cid in sorted(protocol['split']['test']):
        lines.append(f'| {cid} | [查看 PNG](figures/{cid}.png) |')
    for scene in ['sameblue', 'occlusion', 'table']:
        cid = examples[scene]
        lines += ['', f'### {scene} 固定示例', '', '按视频编号选首个，不按效果挑选。', '', f'![{cid}](figures/{cid}.png)', '']
    lines += ['## 结论的边界与下一步', '',
              '当前结果能回答固定层、固定末期去噪步骤的可见人物跨帧读出和简化关联问题；不能证明人物在遮挡期间有可直接读出的三维位置，也不能证明生成器继承了外部保存的记忆。', '',
              '标准视频只有 5 张标注且许多人物位置较稳定，应同时看位置和 RGB 基线，避免把背景／衣着捷径当身份能力。车辆案例与普通连续片段分开解释，跨生成上下文改变还可能导致 activation 分布变化。', '',
              '下一步应基于具体错误决定：若标注区域已串人，优先改善特征或跨帧监督；若标注区域能匹配、预测区域失败，优先解决区域读出；若轨迹可靠但视频自身门位交换，再做记忆反馈生成。', '',
              '[实验协议](protocol.json) · [验证集选择](selection.json) · [对应结果](retrieval.json) · [轨迹指标](tracking.json) · [传播指标](propagation.json) · [车辆完整状态](car_results.json) · [验证记录](validation.json)', '',
              '小文件、报告和 PNG 实际位于 home；较大的数组及帧图在 [data](data)。独立复算与文件核验见 [最终核验](final_verification.json)。']
    (HOME / 'FINDINGS_ZH.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    report()
