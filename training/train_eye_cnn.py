"""Train the scratch CNN. This script is intentionally not run automatically."""
import argparse
import csv
import json
import os
import random
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from eye_data import EyeDataset
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.eye_classification.custom_cnn import CustomEyeCNN

CLASS_TO_IDX = {"Closed_Eyes": 0, "Open_Eyes": 1}


def atomic_torch_save(payload, destination):
    """Write a checkpoint beside its destination and atomically replace it."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as temp:
            temp_path = Path(temp.name)
        torch.save(payload, temp_path)
        os.replace(temp_path, destination)
    except Exception:
        if temp_path is not None:
            try: temp_path.unlink(missing_ok=True)
            except OSError: pass
        raise


def atomic_json(payload, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=destination.parent, suffix=".tmp", delete=False) as temp:
            temp_path = Path(temp.name)
            json.dump(payload, temp, indent=2)
            temp.flush(); os.fsync(temp.fileno())
        os.replace(temp_path, destination)
    except Exception:
        if temp_path is not None:
            try: temp_path.unlink(missing_ok=True)
            except OSError: pass
        raise


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training); total_loss = correct = count = 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if training: optimizer.zero_grad(set_to_none=True)
            logits = model(x); loss = loss_fn(logits, y)
            if training: loss.backward(); optimizer.step()
            total_loss += loss.item() * y.size(0); correct += (logits.argmax(1) == y).sum().item(); count += y.size(0)
    if count == 0: raise RuntimeError("DataLoader produced no samples")
    return total_loss / count, correct / count


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='datasets/eyes/processed'); p.add_argument('--config',default='configs/eye_cnn.yaml')
    p.add_argument('--epochs',type=int,default=50); p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--lr',type=float,default=.001); p.add_argument('--patience',type=int,default=8)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--workers',type=int,default=0)
    p.add_argument('--output',default='models/eyes'); p.add_argument('--results',default='results/eyes')
    a=p.parse_args()
    if a.patience <= 0: p.error('--patience must be strictly positive')
    if a.epochs <= 0: p.error('--epochs must be strictly positive')
    if a.batch_size <= 0: p.error('--batch-size must be strictly positive')

    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    checkpoint=Path(a.output)/run_id/'best_eye_cnn.pth'
    results=Path(a.results)/run_id
    checkpoint.parent.mkdir(parents=True,exist_ok=False); results.mkdir(parents=True,exist_ok=False)
    status_path=results/'run_status.json'
    status={'run_id':run_id,'status':'in_progress','started_utc':datetime.now(timezone.utc).isoformat(),
            'checkpoint':str(checkpoint),'results_dir':str(results),'last_completed_epoch':0}
    atomic_json(status,status_path)
    try:
        seed_all(a.seed); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        train=EyeDataset(a.data,'train',augment=True); val=EyeDataset(a.data,'val')
        bs=a.batch_size
        while True:
            model=None
            try:
                train_loader=DataLoader(train,batch_size=bs,shuffle=True,num_workers=a.workers,pin_memory=device.type=='cuda')
                val_loader=DataLoader(val,batch_size=bs,shuffle=False,num_workers=a.workers,pin_memory=device.type=='cuda')
                model=CustomEyeCNN().to(device); optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4); loss_fn=nn.CrossEntropyLoss()
                x,_=next(iter(train_loader)); model(x.to(device)); del x
                break
            except torch.cuda.OutOfMemoryError:
                if device.type!='cuda' or bs<=1: raise
                del model; torch.cuda.empty_cache(); bs=max(1,bs//2)

        history=[]; best=float('inf'); best_epoch=None; stale=0; stop_reason='max_epochs_reached'
        for epoch in range(1,a.epochs+1):
            try:
                tr=run_epoch(model,train_loader,loss_fn,device,optimizer)
                va=run_epoch(model,val_loader,loss_fn,device)
            except torch.cuda.OutOfMemoryError as exc:
                raise RuntimeError('CUDA out of memory during epoch; stopped without retry because model/optimizer state may have partially changed. The last atomically saved best checkpoint remains valid.') from exc
            row={'epoch':epoch,'train_loss':tr[0],'train_accuracy':tr[1],'val_loss':va[0],'val_accuracy':va[1]}; history.append(row); print(row)
            if va[0]<best:
                best=va[0]; stale=0; best_epoch=epoch
                payload={'model_state_dict':model.state_dict(),
                         'architecture':{'name':'CustomEyeCNN','conv_channels':[32,64,128,256],'hidden_features':128,'dropout':0.5},
                         'class_to_idx':CLASS_TO_IDX,'image_size':64,'input_channels':3,'mean':[.5]*3,'std':[.5]*3,
                         'optimizer':{'name':'AdamW','learning_rate':a.lr,'weight_decay':1e-4},
                         'learning_rate':a.lr,'weight_decay':1e-4,'batch_size':bs,'random_seed':a.seed,
                         'epoch':epoch,'best_validation_loss':best,'val_loss':best,
                         'training_config':{'epochs':a.epochs,'patience':a.patience,'requested_batch_size':a.batch_size,
                                            'effective_batch_size':bs,'data_root':a.data,'augmentation':'horizontal_flip_and_brightness'}}
                atomic_torch_save(payload,checkpoint)
            else: stale+=1
            with (results/'training_history.csv').open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=history[0].keys()); writer.writeheader(); writer.writerows(history); f.flush(); os.fsync(f.fileno())
            import matplotlib.pyplot as plt
            for metric,title in [('loss','Loss'),('accuracy','Accuracy')]:
                fig,ax=plt.subplots(); ax.plot([r['epoch'] for r in history],[r[f'train_{metric}'] for r in history],label='Train'); ax.plot([r['epoch'] for r in history],[r[f'val_{metric}'] for r in history],label='Validation'); ax.set(xlabel='Epoch',ylabel=title); ax.legend(); fig.tight_layout(); fig.savefig(results/f'{metric}_curve.png'); plt.close(fig)
            status['last_completed_epoch']=epoch; status['best_epoch']=best_epoch; status['best_validation_loss']=best
            atomic_json(status,status_path)
            if stale>=a.patience: stop_reason='early_stopping'; print('Early stopping'); break
        if best_epoch is None: raise RuntimeError('No finite validation improvement; no best checkpoint was produced')
        status.update({'status':'completed','completed_utc':datetime.now(timezone.utc).isoformat(),
                       'stop_reason':stop_reason,'best_epoch':best_epoch,'best_validation_loss':best,
                       'checkpoint':str(checkpoint)})
        atomic_json(status,status_path)
        print(f'Best checkpoint: {checkpoint}; status: {status_path}; device={device}; batch_size={bs}')
    except KeyboardInterrupt:
        status.update({'status':'interrupted','interrupted_utc':datetime.now(timezone.utc).isoformat(),
                       'message':'Training interrupted by user; any best checkpoint is from a completed validation epoch.'})
        atomic_json(status,status_path); print(f'Training interrupted. Status: {status_path}'); raise
    except Exception as exc:
        status.update({'status':'failed','failed_utc':datetime.now(timezone.utc).isoformat(),
                       'error':f'{type(exc).__name__}: {exc}'})
        try: atomic_json(status,status_path)
        except Exception: traceback.print_exc()
        raise


if __name__=='__main__': main()
