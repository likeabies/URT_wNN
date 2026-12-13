import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.chdir(Path(__file__).resolve().parents[1])
import fcntl,os,runpy,sys,time
from scripts.lstm_cpu_common import *
def main():
    with (BASE/'training.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=verify();ident=sys.argv[1]
        entry=next(e for e in protocol['conditions'] if e['id']==ident)
        q=read(BASE/'queue_state.json');assert q['attempts'][-1]['id']==ident
        assert not (BASE/ident).exists()
        code=1
        try:
            sys.argv=['runner','--condition',str(entry['condition'])] if entry['phase']=='random' else ['runner','--candidate',entry['candidate']]
            runpy.run_module('scripts.run_lstm_cpu_'+entry['phase'],run_name='__main__')
            code=0
        finally:
            save(BASE/(ident+'_exit.json'),dict(pid=os.getpid(),exit_code=code,ended_at=time.time()))
if __name__=='__main__':main()
