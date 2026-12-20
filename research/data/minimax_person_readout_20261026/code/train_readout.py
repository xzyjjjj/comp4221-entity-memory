"""Small supervised foreground readouts; fixed video splits and no new-video leakage."""
from pathlib import Path
import argparse
import json
import os
import time
import traceback

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path('@ROOT@/data/minimax_person_readout_20261026')
torch.set_num_threads(4)


def write(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def ratio(a, b):
    return float(a / b) if b else None


def summarize(counts):
    tp, fp, fn, tn = counts
    return {'iou': ratio(tp, tp + fp + fn), 'precision': ratio(tp, tp + fp),
            'recall': ratio(tp, tp + fn), 'false_positive_area': ratio(fp, fp + tn)}


class Experiment:
    def __init__(self):
        assert torch.cuda.is_available()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        self.device = torch.device('cuda:0')
        with np.load(ROOT / 'targets.npz') as targets:
            self.fg = torch.tensor(targets['foreground'], device=self.device, dtype=torch.float32)
            self.valid = torch.tensor(targets['valid'], device=self.device, dtype=torch.float32)
        self.target = self.fg / self.valid.clamp_min(1)
        self.rows = json.loads((ROOT / 'frames.json').read_text())
        self.folds = json.loads((ROOT / 'splits.json').read_text())
        self.protocol = json.loads((ROOT / 'protocol.json').read_text())
        print('LOADING FEATURES', flush=True)
        array = np.load(ROOT / 'features.npy', mmap_mode='r')
        self.features = torch.from_numpy(array).to(self.device)
        self.frame_mean = self.features.mean(1)
        print('GPU FEATURES READY', tuple(self.features.shape), torch.cuda.memory_allocated() / 2**30, 'GiB', flush=True)

    def frame_ids(self, clips):
        selected = set(clips)
        return [r['index'] for r in self.rows if r['clip'] in selected]

    def moment(self, frames, mode):
        total = torch.zeros(5376, device=self.device, dtype=torch.float64)
        squared = torch.zeros_like(total)
        count = 0
        for offset in range(0, len(frames), 4):
            idx = frames[offset:offset + 4]
            x = self.features[idx]
            if mode == 'frame_centered':
                x = x - self.frame_mean[idx, None, :]
            total += x.sum((0, 1), dtype=torch.float64)
            squared += x.square().sum((0, 1), dtype=torch.float64)
            count += x.shape[0] * x.shape[1]
        mean = total / count
        scale = (squared / count - mean.square()).clamp_min(1e-6).sqrt()
        return mean.float(), scale.float()

    def input(self, frames, tokens, mode, mean, scale):
        x = self.features[frames, tokens]
        if mode == 'frame_centered':
            x = x - self.frame_mean[frames]
        return (x - mean) / scale

    @torch.no_grad()
    def evaluate(self, model, frames, mode, mean, scale, positive_weight, keep_probs=False):
        model.eval()
        loss_sum = 0.
        weight_sum = 0.
        counts = {}
        probabilities = {}
        tokens = torch.arange(1008, device=self.device)
        for frame in frames:
            frame_idx = torch.full((1008,), frame, device=self.device, dtype=torch.long)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(self.input(frame_idx, tokens, mode, mean, scale))
            logits = logits.float()
            loss = F.binary_cross_entropy_with_logits(logits, self.target[frame], pos_weight=positive_weight, reduction='none')
            loss_sum += float((loss * self.valid[frame]).sum())
            weight_sum += float(self.valid[frame].sum())
            pred = logits >= 0
            fg, bg = self.fg[frame], self.valid[frame] - self.fg[frame]
            counts[frame] = [int((fg * pred).sum()), int((bg * pred).sum()),
                             int((fg * ~pred).sum()), int((bg * ~pred).sum())]
            if keep_probs:
                probabilities[frame] = logits.sigmoid().cpu().numpy()
        return loss_sum / weight_sum, counts, probabilities

    def run(self, fold_name, mode):
        out = ROOT / 'runs' / fold_name / mode
        out.mkdir(parents=True, exist_ok=True)
        if (out / 'complete.json').exists():
            print('SKIP COMPLETE', fold_name, mode, flush=True)
            return
        split = self.folds[fold_name]
        train = self.frame_ids(split['train'])
        validation = self.frame_ids(split['validation'])
        test = self.frame_ids(split['test'])
        assert not (set(train) & set(test) or set(train) & set(validation) or set(test) & set(validation))
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        model = nn.Sequential(nn.Linear(5376, 32), nn.GELU(), nn.Linear(32, 16)).to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
        mean, scale = self.moment(train, mode)
        train_idx = torch.tensor(train, device=self.device)
        positive = self.fg[train_idx].sum()
        negative = self.valid[train_idx].sum() - positive
        positive_weight = negative / positive
        assert torch.isfinite(mean).all() and torch.isfinite(scale).all() and positive > 0
        write(out / 'config.json', {'fold': fold_name, 'mode': mode, 'split': split, 'seed': 42,
                                   'positive_weight': float(positive_weight), 'threshold': .5,
                                   'gpu_physical': os.environ.get('CUDA_VISIBLE_DEVICES'), 'protocol': str(ROOT / 'protocol.json')})
        best, stale, history, best_epoch = float('inf'), 0, [], None
        began = time.monotonic()
        count = len(train) * 1008
        for epoch in range(1, 41):
            model.train()
            permutation = torch.randperm(count, device=self.device)
            total_loss, total_weight = 0., 0.
            for start in range(0, count, 2048):
                chosen = permutation[start:start + 2048]
                frame = train_idx[chosen // 1008]
                token = chosen % 1008
                weight = self.valid[frame, token]
                if not bool(weight.sum() > 0):
                    continue
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = model(self.input(frame, token, mode, mean, scale))
                loss_values = F.binary_cross_entropy_with_logits(logits.float(), self.target[frame, token],
                                                                 pos_weight=positive_weight, reduction='none')
                loss_numerator = (loss_values * weight).sum()
                loss = loss_numerator / weight.sum()
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite training loss')
                loss.backward()
                optimizer.step()
                total_loss += float(loss_numerator.detach())
                total_weight += float(weight.sum())
            validation_loss, _, _ = self.evaluate(model, validation, mode, mean, scale, positive_weight)
            improved = validation_loss < best
            if improved:
                best, best_epoch, stale = validation_loss, epoch, 0
                checkpoint = {'state': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                              'normalization': {'mean': mean.cpu(), 'scale': scale.cpu()}, 'mode': mode,
                              'epoch': epoch, 'validation_loss': validation_loss, 'positive_weight': float(positive_weight),
                              'threshold': .5, 'train_clips': split['train'], 'validation_clips': split['validation']}
                torch.save(checkpoint, out / 'best.tmp.pt')
                (out / 'best.tmp.pt').replace(out / 'best.pt')
            else:
                stale += 1
            status = {'fold': fold_name, 'mode': mode, 'epoch': epoch, 'train_loss': total_loss / total_weight,
                      'validation_loss': validation_loss, 'best_epoch': best_epoch, 'elapsed_seconds': time.monotonic() - began,
                      'peak_gpu_gib': torch.cuda.max_memory_allocated() / 2**30}
            history.append(status)
            write(out / 'history.json', history)
            write(ROOT / 'training_status.json', status)
            print('EPOCH', json.dumps(status), flush=True)
            if stale >= 6:
                break
        checkpoint = torch.load(out / 'best.pt', weights_only=True, map_location=self.device)
        model.load_state_dict(checkpoint['state'])
        test_loss, counts, probabilities = self.evaluate(model, test, mode, mean, scale, positive_weight, True)
        videos = []
        for cid in split['test']:
            frames = [f for f in test if self.rows[f]['clip'] == cid]
            aggregate = np.array([counts[f] for f in frames]).sum(0).tolist()
            valid_pixels = sum(aggregate)
            truth_pixels = aggregate[0] + aggregate[2]
            record = {'clip': cid, 'scene': self.rows[frames[0]]['scene'], 'frames': len(frames),
                      'counts': aggregate, 'has_person': truth_pixels > 0,
                      'clean_negative': truth_pixels == 0 and valid_pixels == len(frames) * 768 * 1344,
                      **summarize(aggregate)}
            videos.append(record)
        summaries = []
        for scene in ['all', 'park', 'table', 'occlusion', 'sameblue', 'empty']:
            vv = [v for v in videos if scene == 'all' or v['scene'] == scene]
            if not vv:
                continue
            pos = [v for v in vv if v['has_person']]
            neg = [v for v in vv if v['clean_negative']]
            def avg(items, key):
                values = [v[key] for v in items if v[key] is not None]
                return float(np.mean(values)) if values else None
            summaries.append({'scene': scene, 'videos': len(vv), 'person_videos': len(pos), 'clean_negative_videos': len(neg),
                              'person_iou': avg(pos, 'iou'), 'person_precision': avg(pos, 'precision'),
                              'person_recall': avg(pos, 'recall'), 'empty_false_positive_area': avg(neg, 'false_positive_area'),
                              'micro_all': summarize(np.array([v['counts'] for v in vv]).sum(0).tolist())})
        write(out / 'metrics.json', {'fold': fold_name, 'mode': mode, 'best_epoch': best_epoch,
                                   'test_weighted_bce': test_loss, 'summary': summaries, 'videos': videos,
                                   'frames': [{'index': f, **self.rows[f], 'counts': counts[f]} for f in test]})
        np.savez_compressed(out / 'test_probabilities.npz', frame_indices=np.array(test),
                            probabilities=np.stack([probabilities[f] for f in test]))
        write(out / 'complete.json', {'fold': fold_name, 'mode': mode, 'best_epoch': best_epoch,
                                     'seconds': time.monotonic() - began, 'test_frames': len(test), 'test_videos': len(videos)})
        print('RUN COMPLETE', fold_name, mode, summaries[0], flush=True)
        del optimizer, model, checkpoint
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', default='9')
    args = parser.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == args.gpu, 'GPU isolation must be set before starting Python'
    started = time.monotonic()
    while not (ROOT / 'cache_ready.json').exists():
        if time.monotonic() - started > 3 * 3600:
            raise TimeoutError('Training cache not ready')
        time.sleep(5)
    try:
        experiment = Experiment()
        from report_readout import report
        report()
        for fold in experiment.folds:
            for mode in ['raw', 'frame_centered']:
                experiment.run(fold, mode)
                report()
        write(ROOT / 'training_complete.json', {'runs': 10, 'seconds': time.monotonic() - started, 'status': 'complete'})
    except BaseException as exc:
        write(ROOT / 'training_error.json', {'error': repr(exc), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
