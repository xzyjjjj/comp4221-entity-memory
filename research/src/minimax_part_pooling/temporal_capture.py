"""Audited first-frame FL2VA generated-token grid; no feature modification."""
from pathlib import Path
import torch


def generated_grid(hidden, image_rows, update_mask, position_ids, canvas_hw):
    rows = image_rows[update_mask.reshape(-1).bool()]
    assert rows.ndim == 1 and rows.unique().numel() == len(rows)
    pos = position_ids.index_select(0, rows).detach().cpu().double()
    tt, yy, xx = (pos[:, i].unique(sorted=True) for i in range(3))
    t, h, w = len(tt), len(yy), len(xx)
    assert t > 1 and (h * 32, w * 32) == tuple(canvas_hw)
    expected = torch.stack(torch.meshgrid(tt, yy, xx, indexing='ij'), -1).reshape(-1, 3)
    torch.testing.assert_close(pos, expected, rtol=0, atol=0)
    assert hidden.ndim == 2 and hidden.shape[1] == 5376
    assert len(rows) == t * h * w
    widths = torch.tensor([1 if k % 5 == 0 else 4 for k in range(t)], dtype=torch.float64)
    starts = torch.cat([torch.zeros(1, dtype=torch.float64), widths[:-1].cumsum(0)])
    observed_starts = (tt - tt[0]) / (5. / 3.)
    # The FP64 layout builder is cast to FP32 by runtime model preparation.
    # A 0.001-frame bound permits its rounding, but cannot hide a frame shift.
    torch.testing.assert_close(observed_starts, starts, rtol=0, atol=1e-3)
    grid = hidden.detach().index_select(0, rows).reshape(t, h, w, 5376).cpu()
    assert torch.isfinite(grid).all()
    return grid, {'rows': rows.cpu(), 'positions': pos.reshape(t, h, w, 3),
                  'nominal_frame_starts': starts.long(), 'nominal_frame_widths': widths.long(),
                  'shape': list(grid.shape), 'order': 'time,y,x,channel',
                  'position_dtype_runtime': str(position_ids.dtype),
                  'max_temporal_roundoff_frames': float((observed_starts-starts).abs().max()),
                  'alignment_note': 'Nominal 1,4,4,4,4 frame spans from packed position IDs; not exact receptive fields. VAE mixes temporal context.'}


def save_generated_capture(hidden, rows, update, positions, metadata, prefix):
    canvas = metadata['canvas']
    grid, mapping = generated_grid(hidden, rows, update, positions,
                                   (canvas['height'], canvas['width']))
    path = Path(prefix).with_suffix('.generated.pt')
    tmp = path.with_suffix('.tmp')
    torch.save({'hidden': grid, 'mapping': mapping,
                'metadata': {**metadata, 'row_kind': 'generated_video'}}, tmp)
    tmp.replace(path)


def change_maps(hidden):
    x = hidden.float()
    assert x.ndim == 4 and x.shape[0] > 1
    a = torch.nn.functional.normalize(x, dim=-1)
    raw = (.5 * (a[1:] - a[:-1]).square().sum(-1)).clamp(0, 2)
    centered = x - x.mean((1, 2), keepdim=True)
    b = torch.nn.functional.normalize(centered, dim=-1)
    centered_delta = (.5 * (b[1:] - b[:-1]).square().sum(-1)).clamp(0, 2)
    relative = (x[1:] - x[:-1]).norm(dim=-1) / (.5 * (x[1:].norm(dim=-1) + x[:-1].norm(dim=-1))).clamp(min=1e-8)
    return {'cosine': raw, 'centered_cosine': centered_delta, 'relative_l2': relative}
