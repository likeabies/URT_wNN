import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.chdir(Path(__file__).resolve().parents[1])
import fcntl,os,subprocess,time
from scripts.lstm_cpu_common import *
NUMERIC={'nonfinite_loss','nonfinite_gradient_after_backward','nonfinite_gradient_after_clipping','nonfinite_parameter_after_step','nonfinite_adam_state_after_step'}
def alive():
    lines=subprocess.check_output(['/bin/ps','-axo','pid=,command='],text=True).splitlines()
    return [s for s in lines if 'python' in s.lower() and ('-m scripts.run_' in s or 'run_lstm_cpu_pytorch.py' in s)]
def decide(conditions,attempts,manifest,failure,exited):
    if not attempts:return ('launch',conditions[0])
    current=conditions[len(attempts)-1]
    complete=manifest.get('status')=='complete' and manifest.get('completed_epoch')==200 and exited.get('exit_code')==0
    numeric=manifest.get('status')=='numerical_failure' and failure.get('stage') in NUMERIC and exited.get('exit_code')==1
    if not(complete or numeric):return ('blocked',None)
    if (current['phase']=='random' and complete) or len(attempts)==len(conditions):return ('done',None)
    return ('launch',conditions[len(attempts)])
def finish(q):
    save(BASE/'summary.json',q)
    target=f'gui/{os.getuid()}/{LABEL}'
    subprocess.run(['/bin/launchctl','disable',target],check=True)
    subprocess.run(['/bin/launchctl','bootout',target],check=False)
def main():
    with (BASE/'controller.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        q=read(BASE/'queue_state.json')
        if q['status']=='done':finish(q);return
        if q['status']=='blocked':return
        try:
            protocol=verify()
            if alive():return
            with (BASE/'training.lock').open('a') as training:
                try:fcntl.flock(training,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:return
                m={};f={};ex={}
                if q['attempts']:
                    last=q['attempts'][-1];root=BASE/last['id']
                    m=read(root/'run_manifest.json') if (root/'run_manifest.json').exists() else {}
                    f=read(root/'numeric_failure.json') if (root/'numeric_failure.json').exists() else {}
                    ex=read(BASE/(last['id']+'_exit.json')) if (BASE/(last['id']+'_exit.json')).exists() else {}
                    last.update(manifest=m,failure=f,exit=ex)
                action,entry=decide(protocol['conditions'],q['attempts'],m,f,ex)
                if action=='blocked':raise RuntimeError('Stopped without verified terminal outcome; no retry')
                if action=='done':
                    q.update(status='done',finished_at=time.time());save(BASE/'queue_state.json',q)
                    finish(q);return
                ident=entry['id'];log=BASE/'logs'/(ident+'.log')
                if (BASE/ident).exists() or log.exists():raise RuntimeError('Existing output/log; no retry')
                q['attempts'].append(dict(id=ident,state='reserved',reserved_at=time.time()))
                q['status']='active';save(BASE/'queue_state.json',q)
                fcntl.flock(training,fcntl.LOCK_UN)
                with log.open('xb') as out:
                    child=subprocess.Popen(['/usr/bin/nohup','/usr/bin/caffeinate','-is',PYTHON,'-u',str(PROJECT/'scripts/run_lstm_cpu_pytorch.py'),ident],cwd=PROJECT,env=dict(os.environ,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',WANDB_MODE='disabled'),stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
                q['attempts'][-1].update(launcher_pid=child.pid,state='launched');save(BASE/'queue_state.json',q)
        except Exception as exc:
            q.update(status='blocked',error=repr(exc),blocked_at=time.time());save(BASE/'queue_state.json',q);raise
if __name__=='__main__':main()
