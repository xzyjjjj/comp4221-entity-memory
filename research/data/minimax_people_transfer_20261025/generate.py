"""One server per GPU group; sequential jobs with read-only feature capture hooks."""
import argparse,json,os,signal,subprocess,time,urllib.request,shutil,datetime
from pathlib import Path
R=Path(__file__).resolve().parent;H3=Path('@ROOT@/runtime')
def main():
 p=argparse.ArgumentParser();p.add_argument('--worker',type=int,choices=[0,1],required=True);a=p.parse_args();worker=a.worker
 protocol=json.loads((R/'protocol.json').read_text())
 selected={f['clip'] for f in json.loads((R/'annotations/manifest.json').read_text())['frames']}
 jobs=[c for c in protocol['clips'] if (c['pair']-1)%2==worker and c['id'] in selected and not (R/'clips'/c['id']/'complete.json').exists()]
 port=31210+worker*20;control=R/f'control{worker}.json';control.unlink(missing_ok=True)
 (R/'logs').mkdir(exist_ok=True)
 def request(path,payload=None,timeout=120):
  req=urllib.request.Request(f'http://127.0.0.1:{port}{path}',data=None if payload is None else json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
  with urllib.request.urlopen(req,timeout=timeout) as response:return json.load(response)
 jobs=[c for c in jobs if not (R/'clips'/c['id']/'complete.json').exists()]
 if not jobs:print('All jobs complete');return
 if shutil.disk_usage(R).free<10*1024**3:raise RuntimeError('Need 10 GiB free before generation')
 try:request('/health',timeout=2)
 except Exception:pass
 else:raise RuntimeError('Port already occupied')
 env=os.environ.copy();cuda=str(H3/'envs/minimax_h3/lib/python3.12/site-packages/nvidia/cu13')
 env.update(CUDA_VISIBLE_DEVICES=','.join(str(i) for i in range(worker*4,worker*4+4)),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',CUDA_HOME=cuda,PATH=cuda+'/bin:'+env['PATH'],LD_LIBRARY_PATH=cuda+'/lib:'+env.get('LD_LIBRARY_PATH',''),PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(R/'hooks')+':@ROOT@/src/minimax_part_pooling',CAR_CAPTURE_CONTROL=str(control),NCCL_PORT=str(port+8))
 cmd=[str(H3/'envs/minimax_h3/bin/sglang'),'serve','--model-path','@ROOT@/models/MiniMax-H3','--model-variant','fl2va','--enable-torch-compile','false','--host','127.0.0.1','--port',str(port),'--master-port',str(port+5),'--scheduler-port',str(6670+worker*20),'--num-gpus','4','--tp-size','4','--ulysses-degree','1','--performance-mode','speed','--vae-cpu-offload']
 logpath=R/'logs'/f'server{worker}.log';log=logpath.open('a');server=subprocess.Popen(cmd,cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 (R/f'worker{worker}_server_pid.txt').write_text(str(server.pid));start=time.monotonic()
 try:
  while True:
   if server.poll() is not None:raise RuntimeError('Server exited; inspect '+str(logpath))
   try:
    request('/health',timeout=2)
    if 'The server is fired up and ready to roll!' in logpath.read_text(errors='replace'):break
   except Exception:pass
   if time.monotonic()-start>1800:raise TimeoutError('server startup')
   time.sleep(3)
  for clip in jobs:
   
   if os.environ.get('RUN_DEADLINE') and datetime.datetime.now(datetime.timezone.utc)>=datetime.datetime.fromisoformat(os.environ['RUN_DEADLINE']):
    print('DEADLINE: no new jobs',flush=True);break
   if shutil.disk_usage(R).free<20*1024**3:raise RuntimeError('Data disk below 20 GiB free')
   out=R/'clips'/clip['id'];payload=json.loads((out/'request.json').read_text())
   control.write_text(json.dumps({'run_id':clip['id'],'out':str(out),'request':payload,'selected_frames':clip['selected_frames'],'expected_frames':clip['expected_frames'],'scan':clip.get('scan',False),'scan_layers':protocol['scan_layers'],'scan_steps':protocol['scan_steps'],'intervention':clip.get('intervention')}))
   begin=time.monotonic();job=request('/v1/videos',payload);(out/'job.json').write_text(json.dumps(job,indent=2));print('SUBMITTED',clip['id'],job['id'],flush=True)
   while True:
    status=request('/v1/videos/'+job['id']);(out/'status.json').write_text(json.dumps(status,indent=2))
    if status.get('status') in ['completed','succeeded']:break
    if status.get('status')=='failed':raise RuntimeError(str(status))
    if time.monotonic()-begin>5400:raise TimeoutError(clip['id'])
    time.sleep(5)
   with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/videos/{job["id"]}/content',timeout=600) as response:(out/'video.mp4').write_bytes(response.read())
   for name in ['capture_done.json','decode_audit.json','latent_step48.pt','layer24_step48.generated.pt']:assert (out/name).exists(),name
   
   info=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,nb_frames','-of','json',str(out/'video.mp4')]))['streams'][0]
   assert int(info['nb_frames'])==clip['expected_frames'] and info['width']==1344 and info['height']==768
   (out/'complete.json').write_text(json.dumps({'seconds':time.monotonic()-begin,'id':clip['id'],'job_id':job['id']}));print('COMPLETE',clip['id'],time.monotonic()-begin,flush=True)
   control.unlink(missing_ok=True)
 except BaseException as e:
  (R/f'worker{worker}_error.json').write_text(json.dumps({'error':repr(e)}));raise
 finally:
  control.unlink(missing_ok=True)
  if server.poll() is None:
   os.killpg(server.pid,signal.SIGTERM)
   try:server.wait(timeout=20)
   except subprocess.TimeoutExpired:os.killpg(server.pid,signal.SIGKILL)
  log.close()
if __name__=='__main__':main()
