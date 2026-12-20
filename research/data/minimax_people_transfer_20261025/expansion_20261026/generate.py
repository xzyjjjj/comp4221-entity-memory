"""Two isolated four-GPU MiniMax services, fixed requests and read-only hooks."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
H3 = Path('@ROOT@/runtime')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=int, choices=[0, 1], required=True)
    args = parser.parse_args()
    worker = args.worker
    protocol = json.loads((ROOT / 'protocol.json').read_text())
    jobs = [c for c in protocol['clips'] if c['worker'] == worker and not (ROOT / 'clips' / c['id'] / 'complete.json').exists()]
    port = 31410 + worker * 20
    control = ROOT / f'control{worker}.json'
    control.unlink(missing_ok=True)
    def request(path, payload=None, timeout=120):
        req = urllib.request.Request(f'http://127.0.0.1:{port}{path}',
                                     data=None if payload is None else json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.load(response)
    if not jobs:
        print('All queued jobs already complete', flush=True)
        return
    try:
        request('/health', timeout=2)
    except Exception:
        pass
    else:
        raise RuntimeError('Refusing to reuse occupied port')
    cuda = str(H3 / 'envs/minimax_h3/lib/python3.12/site-packages/nvidia/cu13')
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=','.join(map(str, protocol['gpu_groups'][worker])), HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', CUDA_HOME=cuda,
               PATH=cuda + '/bin:' + env['PATH'], LD_LIBRARY_PATH=cuda + '/lib:' + env.get('LD_LIBRARY_PATH', ''),
               PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(ROOT / 'hooks') + ':@ROOT@/src/minimax_part_pooling',
               CAR_CAPTURE_CONTROL=str(control), NCCL_PORT=str(port + 8), OMP_NUM_THREADS='4')
    cmd = [str(H3 / 'envs/minimax_h3/bin/sglang'), 'serve', '--model-path', '@ROOT@/models/MiniMax-H3',
           '--model-variant', 'fl2va', '--enable-torch-compile', 'false', '--host', '127.0.0.1', '--port', str(port),
           '--master-port', str(port + 5), '--scheduler-port', str(6870 + worker * 20), '--num-gpus', '4',
           '--tp-size', '4', '--ulysses-degree', '1', '--performance-mode', 'speed', '--vae-cpu-offload']
    with (ROOT / 'logs' / f'server{worker}.log').open('a') as log:
        server = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        (ROOT / f'worker{worker}_server_pid.txt').write_text(str(server.pid))
        started = time.monotonic()
        completed, failed = [], []
        try:
            while True:
                if server.poll() is not None:
                    raise RuntimeError('Generation server exited during startup')
                try:
                    request('/health', timeout=2)
                    if 'The server is fired up and ready to roll!' in (ROOT / 'logs' / f'server{worker}.log').read_text(errors='replace'):
                        break
                except Exception:
                    if time.monotonic() - started > 1800:
                        raise TimeoutError('Generation server startup')
                    time.sleep(3)
            for clip in jobs:
                if clip['id'] not in protocol['smoke_ids']:
                    while not all((ROOT / 'clips' / cid / 'complete.json').exists() for cid in protocol['smoke_ids']):
                        if any((ROOT / 'clips' / cid / 'failed.json').exists() for cid in protocol['smoke_ids']):
                            raise RuntimeError('Initial five-video technical smoke failed; batch paused')
                        if time.monotonic() - started > 6 * 3600:
                            raise TimeoutError('Initial technical smoke gate')
                        time.sleep(5)
                if shutil.disk_usage(ROOT).free < protocol['disk_reserve_gib'] * 1024 ** 3:
                    raise RuntimeError('Data volume below reserved free space')
                out = ROOT / 'clips' / clip['id']
                payload = json.loads((out / 'request.json').read_text())
                assert hashlib.sha256((out / 'request.json').read_bytes()).hexdigest() == clip['request_sha256']
                control.write_text(json.dumps({'run_id': clip['id'], 'out': str(out), 'request': payload,
                    'selected_frames': clip['selected_frames'], 'expected_frames': clip['expected_frames'],
                    'scan': False, 'scan_layers': [], 'scan_steps': []}))
                begin = time.monotonic()
                try:
                    if server.poll() is not None:
                        raise RuntimeError('Generation server exited')
                    job = request('/v1/videos', payload)
                    (out / 'job.json').write_text(json.dumps(job, indent=2))
                    print('SUBMITTED', clip['id'], job['id'], flush=True)
                    while True:
                        status = request('/v1/videos/' + job['id'])
                        (out / 'status.json').write_text(json.dumps(status, indent=2))
                        if status.get('status') in ['completed', 'succeeded']:
                            break
                        if status.get('status') == 'failed':
                            raise RuntimeError(str(status))
                        if time.monotonic() - begin > protocol['per_job_timeout_seconds']:
                            raise TimeoutError(clip['id'])
                        time.sleep(5)
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/videos/{job["id"]}/content', timeout=600) as response:
                        (out / 'video.mp4').write_bytes(response.read())
                    for name in ['capture_done.json', 'decode_audit.json', 'latent_step48.pt', 'layer24_step48.generated.pt']:
                        assert (out / name).exists(), name
                    info = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                        '-show_entries', 'stream=width,height,nb_frames', '-of', 'json', str(out / 'video.mp4')]))['streams'][0]
                    assert (int(info['nb_frames']), info['width'], info['height']) == (107, 1344, 768)
                    audit = json.loads((out / 'decode_audit.json').read_text())
                    assert audit['final_snapshot_equals_native_decoder_input']
                    captured = json.loads((out / 'capture_done.json').read_text())
                    assert captured['shape'][1:] == [24, 42, 5376]
                    for frame in clip['selected_frames']:
                        assert hashlib.sha256((out / 'frames' / f'f{frame:03d}.png').read_bytes()).hexdigest() == audit['selected_frame_sha256'][str(frame)]
                    result = {'id': clip['id'], 'seconds': time.monotonic() - begin, 'job_id': job['id'],
                              'technical_qc': True, 'semantic_review': 'pending', 'annotation': 'pending'}
                    (out / 'complete.json').write_text(json.dumps(result, indent=2))
                    completed.append(result)
                    print('COMPLETE', clip['id'], result['seconds'], flush=True)
                    if all((ROOT / 'clips' / cid / 'complete.json').exists() for cid in protocol['smoke_ids']):
                        (ROOT / 'smoke_technical_pass.json').write_text(json.dumps({'ids': protocol['smoke_ids'], 'semantic_review': 'pending'}))
                except Exception as exc:
                    failure = {'id': clip['id'], 'error': repr(exc), 'seconds': time.monotonic() - begin}
                    (out / 'failed.json').write_text(json.dumps(failure, indent=2))
                    failed.append(failure)
                    print('FAILED', clip['id'], repr(exc), flush=True)
                    # A timeout may leave a request running; never change its capture control.
                    if isinstance(exc, TimeoutError) or server.poll() is not None:
                        raise
                finally:
                    control.unlink(missing_ok=True)
        except BaseException as exc:
            (ROOT / f'worker{worker}_error.json').write_text(json.dumps({'error': repr(exc)}))
            raise
        finally:
            control.unlink(missing_ok=True)
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait()
            (ROOT / f'worker{worker}_done.json').write_text(json.dumps({'completed_this_run': completed,
                'failed_this_run': failed, 'finished': datetime.datetime.now().isoformat(),
                'all_assigned_complete': all((ROOT / 'clips' / c['id'] / 'complete.json').exists()
                                             for c in protocol['clips'] if c['worker'] == worker)}, indent=2))


if __name__ == '__main__':
    main()
