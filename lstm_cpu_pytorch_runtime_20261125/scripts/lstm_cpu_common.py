import hashlib,json,os
from pathlib import Path
BASE=Path('/Users/joganghyeon/URT_wNN/results/lstm_variable_length_cpu_pytorch_20261125')
PROJECT=Path('/Users/joganghyeon/URT_wNN/lstm_cpu_pytorch_runtime_20261125')
PYTHON='/Users/joganghyeon/URT_wNN/.venv/bin/python'
LABEL='org.urt.lstm-variable-length-cpu-pytorch-20261125'
def read(p):return json.loads(p.read_text())
def save(p,v):
    tmp=p.with_suffix('.tmp')
    with tmp.open('w') as f:
        json.dump(v,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    tmp.replace(p)
def verify():
    p=read(BASE/'protocol.json')
    for path,h in p['hashes'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=h:raise RuntimeError('Provenance mismatch: '+path)
    return p
