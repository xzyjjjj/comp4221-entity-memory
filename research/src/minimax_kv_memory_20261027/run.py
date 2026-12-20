"""Two isolated four-GPU servers, source capture and paired target trials."""
import concurrent.futures
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
import urllib.request

HOME = Path(__file__).resolve().parent
DATA = Path('@ROOT@/data/minimax_kv_memory_20261027')
H3 = Path('@ROOT@/runtime')
CAR = Path('@ROOT@/src/minimax_car_hidden_seats')
PROTOCOL = json.loads((HOME / 'protocol.json').read_text())
source_ready, abort = threading.Event(), threading.Event()
lock = threading.Lock()
progress = {}


def update(name, state, **extra):
    with lock:
        progress[name] = {'state': state, 'time': time.strftime('%Y-%m-%d %H:%M:%S'), **extra}
        tmp = HOME / 'progress.tmp'
        tmp.write_text(json.dumps(progress, indent=2))
        tmp.replace(HOME / 'progress.json')
    print(name, state, extra, flush=True)


def worker(worker_id):
    port = 31120 + 30 * worker_id
    work = DATA / f'worker{worker_id}'
    work.mkdir(exist_ok=True)
    control = work / 'control.json'
    control.unlink(missing_ok=True)
    def request(path, payload=None, timeout=30):
        req = urllib.request.Request(f'http://127.0.0.1:{port}{path}',
             data=None if payload is None else json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    try:
        request('/health', timeout=2)
    except Exception:
        pass
    else:
        raise RuntimeError(f'Port {port} occupied')
    env = os.environ.copy()
    cuda = str(H3 / 'envs/minimax_h3/lib/python3.12/site-packages/nvidia/cu13')
    env.update(CUDA_VISIBLE_DEVICES=','.join(str(i) for i in range(worker_id*4, worker_id*4+4)),
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
               CUDA_HOME=cuda, PATH=cuda+'/bin:'+env['PATH'], LD_LIBRARY_PATH=cuda+'/lib:'+env.get('LD_LIBRARY_PATH', ''),
               PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(HOME / 'hooks'), KV_MEMORY_CONTROL=str(control),
               NCCL_PORT=str(port+8), OMP_NUM_THREADS='4')
    cmd = [str(H3 / 'envs/minimax_h3/bin/sglang'), 'serve', '--model-path', '@ROOT@/models/MiniMax-H3',
           '--model-variant', 'fl2va', '--enable-torch-compile', 'false', '--host', '127.0.0.1', '--port', str(port),
           '--master-port', str(port+5), '--scheduler-port', str(6810+worker_id*20), '--num-gpus', '4', '--tp-size', '4',
           '--ulysses-degree', '1', '--performance-mode', 'speed', '--vae-cpu-offload']
    log_path = HOME / f'server{worker_id}.log'
    log = log_path.open('w')
    server = subprocess.Popen(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (work / 'server_pid.txt').write_text(str(server.pid))
    try:
        update(f'worker{worker_id}', 'loading', pid=server.pid)
        start = time.monotonic()
        while True:
            if abort.is_set() or server.poll() is not None:
                raise RuntimeError('Server exited or other worker failed')
            try:
                request('/health', timeout=2)
                if 'The server is fired up and ready to roll!' in log_path.read_text(errors='replace'):
                    break
            except Exception:
                pass
            if time.monotonic() - start > 1800:
                raise TimeoutError('startup')
            time.sleep(3)

        def trial(name, mode, segment, steps):
            out = DATA / name
            out.mkdir(exist_ok=True)
            payload = json.loads((HOME / f'request_segment{segment}.json').read_text())
            cfg = {'out': str(out), 'mode': mode, 'steps': steps,
                   'indices': PROTOCOL['generated_grid_flat_indices'], 'person_labels': PROTOCOL['person_labels'],
                   'memory': str(DATA / 'source_capture'),
                   'source_capture': str(CAR / 'position_probe_20261018/segment1/layer24_step48.generated.pt')}
            tmp = control.with_suffix('.tmp')
            tmp.write_text(json.dumps(cfg))
            tmp.replace(control)
            (out / 'config.json').write_text(json.dumps(cfg, indent=2))
            (out / 'request.json').write_text(json.dumps(payload, indent=2))
            start = time.monotonic()
            job = request('/v1/videos', payload, timeout=120)
            (out / 'job.json').write_text(json.dumps(job, indent=2))
            update(name, 'running', job_id=job['id'], worker=worker_id)
            while True:
                if abort.is_set() or server.poll() is not None:
                    raise RuntimeError('Server exited or other worker failed')
                status = request('/v1/videos/' + job['id'])
                if status.get('status') in ['completed', 'succeeded']:
                    break
                if status.get('status') == 'failed':
                    raise RuntimeError(str(status))
                if time.monotonic() - start > 5400:
                    raise TimeoutError(name)
                time.sleep(5)
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/videos/{job["id"]}/content', timeout=600) as r:
                (out / 'video.mp4').write_bytes(r.read())
            assert (out / 'decode.json').exists()
            if mode == 'capture':
                assert len(list(out.glob('memory_s*_r*.pt'))) == len(steps)*4
            if mode == 'inject':
                for rank in range(4):
                    rows = [json.loads(s) for s in (out / f'audit_rank{rank}.jsonl').read_text().splitlines()]
                    assert [r['step'] for r in rows if r['event'] == 'injection'] == steps
            elapsed = time.monotonic() - start
            (out / 'complete.json').write_text(json.dumps({'seconds': elapsed, 'status': 'complete'}))
            update(name, 'complete', seconds=elapsed)

        if worker_id == 0:
            trial('source_capture', 'capture', 1, PROTOCOL['capture_steps'])
            subprocess.run([os.sys.executable, str(HOME / 'align_memory.py')], check=True)
            source_ready.set()
            trial('mid_24_28', 'inject', 2, PROTOCOL['variants']['mid_24_28'])
            trial('midlate_24_48', 'inject', 2, PROTOCOL['variants']['midlate_24_48'])
        else:
            trial('baseline_replay', 'baseline', 2, [])
            while not source_ready.wait(3):
                if abort.is_set():
                    raise RuntimeError('Source capture failed')
            trial('late_44_48', 'inject', 2, PROTOCOL['variants']['late_44_48'])
    except BaseException as e:
        abort.set()
        update(f'worker{worker_id}', 'failed', error=repr(e))
        raise
    finally:
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=25)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait()
        log.close()


if __name__ == '__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(worker, i) for i in range(2)]
        for future in futures:
            future.result()
    update('all', 'generation_complete')
