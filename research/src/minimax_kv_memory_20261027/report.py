"""Render original images, memory selections, and paired generation changes."""
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HOME = Path(__file__).resolve().parent
DATA = Path('@ROOT@/data/minimax_kv_memory_20261027')
CAR = Path('@ROOT@/src/minimax_car_hidden_seats')
CN = '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
LATIN = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
FONTS = {False: ImageFont.truetype(CN, 18), True: ImageFont.truetype(LATIN, 18)}
COLORS = np.array([[0, 0, 0], [245, 55, 55], [35, 120, 255], [245, 205, 35]])


def label(draw, xy, text):
    x, y = xy
    for c in text:
        font = FONTS[ord(c) < 128]
        draw.text((x, y), c, font=font, fill='black')
        x += draw.textlength(c, font=font)


def compare_videos(a, b):
    ca, cb = cv2.VideoCapture(str(a)), cv2.VideoCapture(str(b))
    errors, maximum = [], 0
    while True:
        ra, fa = ca.read()
        rb, fb = cb.read()
        assert ra == rb
        if not ra:
            break
        assert fa.shape == fb.shape
        delta = np.abs(fa.astype(float) - fb)
        errors.append(float(delta.mean()))
        maximum = max(maximum, int(delta.max()))
    ca.release()
    cb.release()
    assert len(errors) == 192
    return {'frames': len(errors), 'mean_absolute_RGB_0_255': float(np.mean(errors)),
            'max_absolute_RGB_0_255': maximum, 'decoded_frames_exact': maximum == 0}


def main():
    protocol = json.loads((HOME / 'protocol.json').read_text())
    variants = ['baseline_replay'] + list(protocol['variants'])
    for name in ['source_capture'] + variants:
        assert (DATA / name / 'complete.json').exists(), name
    verification = {}
    for name, segment in [('source_capture', 1), ('baseline_replay', 2)]:
        verification[name] = compare_videos(DATA / name / 'video.mp4',
                         CAR / f'position_probe_20261018/segment{segment}/video.mp4')
    for name in protocol['variants']:
        verification[name] = compare_videos(DATA / name / 'video.mp4', DATA / 'baseline_replay/video.mp4')
    audits = {}
    for name in ['source_capture'] + list(protocol['variants']):
        audit = []
        for r in range(4):
            records = [json.loads(line) for line in (DATA / name / f'audit_rank{r}.jsonl').read_text().splitlines()]
            event = 'capture' if name == 'source_capture' else 'injection'
            steps = protocol['capture_steps'] if name == 'source_capture' else protocol['variants'][name]
            assert [v['step'] for v in records if v['event'] == event] == steps
            audit.extend(records)
        audits[name] = audit
    width, height = 448, 286
    titles = ['无注入重放', '中期 24-28', '末期 44-48', '中后期 24-48']
    frames = [0, 24, 48, 60, 72, 96, 110, 144, 168, 191]
    for part, selected in [('early', frames[:5]), ('late', frames[5:])]:
        canvas = Image.new('RGB', (width*4, height*len(selected)), 'white')
        draw = ImageDraw.Draw(canvas)
        for row, frame in enumerate(selected):
            for col, (name, title) in enumerate(zip(variants, titles)):
                picture = Image.open(DATA / name / 'frames' / f'f{frame:03d}.png').convert('RGB')
                label(draw, (col*width+4, row*height+3), f'f{frame:03d} {title}')
                canvas.paste(picture.resize((width, 256)), (col*width, row*height+28))
        canvas.save(HOME / 'figures' / f'comparison_{part}.png')
    canvas = Image.new('RGB', (width*2, height*3), 'white')
    draw = ImageDraw.Draw(canvas)
    for row, selection in enumerate(protocol['memory_frames']):
        source = Image.open(selection['source']).convert('RGB')
        grid = np.load(selection['label_path'])
        mask = np.asarray(Image.fromarray(grid.astype(np.int32)).resize(source.size, Image.Resampling.NEAREST))
        rgb = np.array(source)
        chosen = mask > 0
        rgb[chosen] = (.45*rgb[chosen] + .55*COLORS[mask[chosen]]).astype(np.uint8)
        for col, pic in enumerate([source, Image.fromarray(rgb)]):
            label(draw, (col*width+4, row*height+3), f'f{selection["frame"]:03d} ' + ['上车原图', '写入记忆的人物 token'][col])
            canvas.paste(pic.resize((width, 256)), (col*width, row*height+28))
    canvas.save(HOME / 'figures/memory_tokens.png')
    (HOME / 'verification.json').write_text(json.dumps({'video_comparisons': verification,
                                                       'hook_audits': audits}, indent=2))
    lines = ['# MiniMax-H3 人物 K/V 记忆拼接：首轮干预实验', '',
             '单个上车／下车案例，固定 seed=42，冻结模型；没有训练 adapter。报告中的“改变画面”不等于“修复门位交换”。', '',
             '## 先看结果', '',
             '**三个注入窗口均未修复本案例的红蓝门位交换。** 对 10 个采样时刻的原图检查中，红衣人物仍从近侧后门出来、蓝衣人物仍从近侧前门出来；持续注入 24–48 步也没有改变这个结果。没有看到明显新增人物或整体画面崩坏，但未作逐帧细粒度画质评分。', '',
             '技术通路已验证：上车捕获与下车 baseline 各 192 帧均精确重放；新增 K/V 改变了 attention 输出，最终视频像素也改变。因此这不是 hook 未生效，但也不能把它称为成功的空间记忆控制。具体画面判据见 [视觉审核](VISUAL_REVIEW_ZH.md)。', '',
             '## 实验设置', '',
             '使用现有 VDM queue 传播结果，在上车 f023、f048、f070 选出 414 个 token，按传播标签计：ID1 红色 92、ID2 蓝色 313、ID3 黄色 9。标签来自传播，不是各时刻 GT：例如远侧灰衣人物的一部分被传播为蓝色。选取规则是所有非背景 token 的并集，标签编号不参与 attention。没有使用下车 GT 或手工车门坐标进行引导。', '',
             '每个 token 的 K 和 V 各有 56 个 head、每 head 128 维；TP=4 时每张 GPU 保存 14 个 head。它们不是之前的 5376 维 block 输出；之前的 activation 只用于传播并选择 token。', '',
             '![上车原图与实际记忆 token](figures/memory_tokens.png)', '',
             '仅修改零起始 block 24。50 步请求实际执行 49 次去噪前向（索引 0–48）；分别在 24–28、44–48、24–48 注入。每步读取上车同层、相同 sigma 的 K/V。', '',
             '本轮捕获 Q/K 归一化及 RoPE 之后的 K，以及 V。检查发现上车／下车的时间原点分别为 658、1577，含不同文本前缀偏移。因此在第一次注入前，将历史 K 的时间 RoPE 旋转平移 +919，对齐两段原点；保留片段内相对时间和空间坐标，V 不变。原始 K/V 另存备份。该策略不是将上车过程倒放，也没有显式门位映射。', '',
             '时间对齐使用模型实际的 RoPE 频率，已检查旋转组合与 K 范数误差；见 [位置编码对齐](memory_alignment.json)。这与草案中的“捕获 RoPE 前 K”不同：本轮对已旋转 K 再旋转，存在少量 BF16 重量化误差。', '',
             '在包含生成视频的 packed document 中，将 414 条历史 K/V 追加到当前 K/V，当前 Q 不变，做一次共同 softmax。该文档中的文本、音频和视频 query 都可访问记忆；其他 packed document 不受影响。没有额外空间门区损失、记忆加权偏置或重复记忆增强。', '',
             '所有未启用层与步骤调用原实现。捕获本身只读，并做空记忆后端一致性检查。新增 attention 的小张量测试与独立稠密参考一致，检查了不同 packed document 的隔离。', '',
             '## 重放与实际干预核验', '',
             '| 对比 | 视频帧数 | 平均像素绝对差（0–255） | 最大像素差 |', '|---|---:|---:|---:|']
    for name, result in verification.items():
        lines.append(f'| {name} | {result["frames"]} | {result["mean_absolute_RGB_0_255"]:.6f} | {result["max_absolute_RGB_0_255"]} |')
    lines += ['', '前两行分别与历史上车、下车视频比较，后三行与本次无注入重放比较。像素差只衡量干预有没有改变视频，不是人物身份、位置或画质得分。', '',
              '## 实际生成画面', '',
              '每行同一视频帧，从左到右：无注入、中期注入、末期注入、中后期注入。此处展示原始生成图像，不用我们自己的读出器预测充当真实生成效果。', '',
              '![下车前半段对照](figures/comparison_early.png)', '',
              '![下车后半段对照](figures/comparison_late.png)', '',
              '## 视频与审计记录', '']
    for name in ['source_capture'] + variants:
        lines.append(f'- [{name} 视频](data/{name}/video.mp4)')
    lines += ['', '[实验协议](protocol.json) · [核验数据](verification.json) · [运行进度](progress.json)', '',
              '视觉审核结论另见 [视觉审核](VISUAL_REVIEW_ZH.md)。本轮无新增下车像素标注，不报告未经标注支持的 IoU 或身份正确率。', '',
              '## 结果能说明什么', '',
              '这次验证的是单层、414 条历史 token、三个中后期窗口、对齐时间原点后的直接 K/V 拼接。它没有纠正这个固定案例，不能扩大为“所有记忆注入都无效”或“activation 没有位置表示”。', '',
              '后续应先测量当前 query 实际分配给历史记忆的 attention 权重，再逐项检查读取强度、注入层或更早步骤。单纯继续延长同一层的中后期窗口，本轮没有看到门位收益。', '',
              '[最终文件与一致性核验](complete.json) · [架构草案](../minimax_kv_memory_architecture_zh.md)']
    (HOME / 'FINDINGS_ZH.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(verification, indent=2))


if __name__ == '__main__':
    main()
