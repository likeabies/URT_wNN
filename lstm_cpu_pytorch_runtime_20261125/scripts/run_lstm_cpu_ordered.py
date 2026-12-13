"""Sequential-T paired control; unchanged safe Adam and clipping training loop."""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import signal
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import wandb
from src.cpu_pytorch_lstm import VariableLengthLSTM
from src.sequential_t_lstm import generate_shared as generate, batches
from src.grid50_gradient_clipping import clip_global_norm64
from src.train import ann_weighted_cross_entropy
from src.utils import set_seed

PHASE='ordered'
ROOT=Path('/Users/joganghyeon/URT_wNN/results/lstm_variable_length_cpu_pytorch_20261125')
FIELDS=['epoch','batch','T','loss','pre_clip_global_grad_norm',
        'post_clip_global_grad_norm','clip_coefficient','clipped','pre_clip_max_abs_grad']
STOP=False

def stop(signum,frame):
    global STOP
    STOP=True

def save(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    tmp.replace(path)

def telemetry(fn,*args,**kwargs):
    try:return fn(*args,**kwargs)
    except Exception as exc:print('W&B warning:',repr(exc),flush=True)

def main():
    global ROOT
    parser=argparse.ArgumentParser()
    parser.add_argument('--candidate',choices=['ASC-020','DESC-020','ASC-030','DESC-030','ASC-040','DESC-040','ASC-025','DESC-025','ASC-035','DESC-035'],required=True)
    parser.add_argument('--config',default='configs/lstm_sequential_t_grid25_20261027.json')
    args=parser.parse_args()
    w2=int(args.candidate.split('-')[1])/100
    batch_size=256
    from scripts.lstm_cpu_common import BASE, read, verify
    protocol=verify()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(8)
    torch.set_default_dtype(torch.float32)
    c=read(BASE/('random_config.json' if PHASE=='random' else 'ordered_config.json'))
    entry=next(e for e in protocol['conditions'] if e['phase']==PHASE and
               (e.get('condition')==getattr(args,'condition',None) if PHASE=='random' else e.get('candidate')==args.candidate))
    ROOT=BASE/entry['id']
    c.update(w2=w2,batch_size=batch_size,experiment='lstm_variable_length_cpu_pytorch_20261125',device='cpu',cpu_threads=4,cpu_interop_threads=8)
    if PHASE=='ordered':
        c.update(ordering='ascending' if args.candidate.startswith('ASC') else 'descending',candidate=args.candidate)
    ROOT.mkdir(parents=True,exist_ok=False)
    state=dict(status='initializing',protocol=c,device='cpu',completed_epoch=0,pid=os.getpid(),
               source_hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
                [__file__,'src/sequential_t_lstm.py','src/variable_length_lstm.py',
                 'src/grid50_gradient_clipping.py','src/train.py','src/model.py','src/data.py']})
    save(ROOT/'run_manifest.json',state)
    wr=None;context={}
    def finite(condition,stage):
        if not condition:
            diagnostics=dict(context)
            diagnostics['gradient_norm']=str(torch.linalg.vector_norm(torch.cat([p.grad.detach().flatten().double() for p in params if p.grad is not None])).item()) if any(p.grad is not None for p in params) else None
            diagnostics['optimizer_state_nonfinite']=any(not bool(torch.isfinite(v).all()) for st in opt.state.values() for v in st.values() if torch.is_tensor(v))
            diagnostics['pre_clip_global_norm']=diagnostics.get('pre_clip_global_norm') or diagnostics['gradient_norm']
            diagnostics['first_nonfinite']=None
            for name,p in model.named_parameters():
                tensors=({'gradient':p.grad} if 'gradient' in stage else {'parameter':p} if 'parameter' in stage else opt.state.get(p,{}))
                for key,v in tensors.items():
                    if torch.is_tensor(v) and not bool(torch.isfinite(v).all()):
                        diagnostics['first_nonfinite']={'parameter':name,'state':key};break
                if diagnostics['first_nonfinite']:break
            if stage=='nonfinite_loss':diagnostics['first_nonfinite']={'tensor':'loss'}
            save(ROOT/'numeric_failure.json',dict(stage=stage,**diagnostics))
            raise FloatingPointError(stage)
    try:
        raw,meta=generate(Path(c.get('training_dataset',ROOT.parent/'datasets/train')),c,'train')
        assert meta['n']==600000 and all(v['n']==c['allocation'][t] and v['unit_root']==v['stationary']==v['n']//2 for t,v in meta['by_T'].items())
        state['training_data']=meta
        set_seed(c['model_seed'])
        model=VariableLengthLSTM().to('cpu')
        opt=torch.optim.Adam(model.parameters(),lr=0.001)
        params=list(model.parameters())
        wr=telemetry(wandb.init,project='URT_wNN',group=c['experiment'],name=args.candidate+'_ms7',
                     config=dict(c,training_fingerprint=meta['fingerprint']),mode='disabled')
        state.update(status='training',wandb_url=wr.url if wr else None,wandb_id=wr.id if wr else None)
        save(ROOT/'run_manifest.json',state)
        print(f'PID={os.getpid()} fresh model epoch=1 w2={w2} batch_size={batch_size} CPU; W&B={state["wandb_url"]}',flush=True)
        with (ROOT/'batch_gradients.csv').open('x',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=FIELDS);writer.writeheader();stream.flush()
            for epoch in range(1,201):
                model.train();start=perf_counter()
                seen=np.zeros(600000,dtype=np.int8);total_loss=0.;correct=0;total=0
                for batch,(x,y,lengths,ids) in enumerate(batches(raw,batch_size,model_seed=7,epoch=epoch,ordering=c['ordering']),1):
                    np.add.at(seen,ids,1)
                    assert bool((lengths==x.shape[1]).all())
                    context=dict(epoch=epoch,batch=batch,T=int(x.shape[1]),w2=w2,batch_size=batch_size,loss=None,pre_clip_global_norm=None,post_clip_global_norm=None)
                    x=x.to('cpu');y=y.to('cpu');opt.zero_grad(set_to_none=True)
                    logits=model(x,lengths);loss=ann_weighted_cross_entropy(logits,y,1.,w2)
                    loss_value=loss.item()
                    context['loss']=loss_value if math.isfinite(loss_value) else str(loss_value)
                    finite(math.isfinite(loss_value),'nonfinite_loss')
                    loss.backward()
                    grads=torch.cat([p.grad.detach().flatten() for p in params])
                    finite(bool(torch.isfinite(grads).all()),'nonfinite_gradient_after_backward')
                    pre_max=grads.abs().max().item()
                    clip=clip_global_norm64(params,c['max_norm'])
                    context.update(clip)
                    finite(all(bool(torch.isfinite(p.grad).all()) for p in params),'nonfinite_gradient_after_clipping')
                    writer.writerow(dict(epoch=epoch,batch=batch,T=x.shape[1],loss=loss_value,
                        pre_clip_global_grad_norm=clip['pre_clip_global_norm'],
                        post_clip_global_grad_norm=clip['post_clip_global_norm'],
                        clip_coefficient=clip['clip_coefficient'],clipped=int(clip['clipped']),
                        pre_clip_max_abs_grad=pre_max))
                    stream.flush()
                    opt.step()
                    finite(all(bool(torch.isfinite(p).all()) for p in params),'nonfinite_parameter_after_step')
                    finite(all(bool(torch.isfinite(v).all()) for s in opt.state.values()
                               for v in s.values() if torch.is_tensor(v)),'nonfinite_adam_state_after_step')
                    total_loss+=loss_value*len(y);correct+=(logits.argmax(1)==y).sum().item();total+=len(y)
                assert batch==sum(math.ceil(n/batch_size) for n in c['allocation'].values()) and bool((seen==1).all()) and total==600000
                seconds=perf_counter()-start
                checkpoint=ROOT/f'epoch_{epoch:03d}.pt';tmp=checkpoint.with_suffix('.tmp')
                assert not checkpoint.exists()
                with tmp.open('xb') as f:
                    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,
                        torch_rng=torch.get_rng_state(),
                        python_rng=random.getstate(),numpy_rng=np.random.get_state(),
                        shuffle=dict(model_seed=7,next_epoch=epoch+1,
                                     algorithm='numpy.default_rng(SeedSequence([model_seed,epoch,917])); within-T shuffle only', ordering=c['ordering']),
                        protocol=c),f)
                    f.flush();os.fsync(f.fileno())
                tmp.replace(checkpoint)
                state.update(completed_epoch=epoch,last_epoch_seconds=seconds,checkpoint=str(checkpoint),
                             checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
                save(ROOT/'run_manifest.json',state)
                if wr:telemetry(wr.log,dict(epoch=epoch,train_loss=total_loss/total,train_acc=correct/total,
                                           train_seconds=seconds))
                print(f'Completed epoch={epoch} seconds={seconds:.3f}; samples={total}; checkpoint saved',flush=True)
                if STOP:
                    state['status']='paused_clean';save(ROOT/'run_manifest.json',state);return
        state['status']='complete';save(ROOT/'run_manifest.json',state)
    except Exception as exc:
        state.update(status='numerical_failure' if isinstance(exc,FloatingPointError) else 'infrastructure_error',error=repr(exc));save(ROOT/'run_manifest.json',state)
        raise
    finally:
        if wr:telemetry(wr.finish)

if __name__=='__main__':
    for sig in [signal.SIGUSR1,signal.SIGTERM,signal.SIGINT]:signal.signal(sig,stop)
    main()
