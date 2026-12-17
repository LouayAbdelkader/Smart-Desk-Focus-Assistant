"""Evaluate a trained checkpoint once over the independent test split."""
import argparse, json, sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from models.eye_classification.custom_cnn import CustomEyeCNN
from training.eye_data import EyeDataset


def latest_completed_checkpoint(root):
    """Select only a checkpoint whose run status explicitly says completed."""
    root = Path(root)
    runs = []
    for status_file in root.glob("*/run_status.json"):
        try:
            status = json.loads(status_file.read_text(encoding="utf-8"))
            checkpoint = Path(status["checkpoint"])
            if status.get("status") == "completed" and checkpoint.is_file():
                runs.append((status_file.stat().st_mtime, checkpoint))
        except (OSError, ValueError, KeyError):
            continue
    if not runs:
        raise FileNotFoundError(f"No completed checkpoint found under {root}; pass --checkpoint explicitly")
    return max(runs, key=lambda item: item[0])[1]


def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='datasets/eyes/processed'); p.add_argument('--checkpoint'); p.add_argument('--results',default='results/eyes'); p.add_argument('--batch-size',type=int,default=16); a=p.parse_args()
    checkpoint=Path(a.checkpoint) if a.checkpoint else latest_completed_checkpoint('models/eyes')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); ck=torch.load(checkpoint,map_location=device,weights_only=True)
    expected={'Closed_Eyes':0,'Open_Eyes':1}
    if ck.get('class_to_idx',expected)!=expected: raise ValueError(f"Checkpoint class mapping is incompatible: {ck.get('class_to_idx')}")
    model=CustomEyeCNN().to(device); model.load_state_dict(ck['model_state_dict']); model.eval()
    ds=EyeDataset(a.data,'test',image_size=ck.get('image_size',64),mean=ck.get('mean',[.5]*3),std=ck.get('std',[.5]*3)); loader=DataLoader(ds,batch_size=a.batch_size,shuffle=False)
    truth=[]; pred=[]
    with torch.inference_mode():
        for x,y in loader: pred.extend(model(x.to(device)).argmax(1).cpu().tolist()); truth.extend(y.tolist())
    names=['Closed_Eyes','Open_Eyes']; labels=[0,1]
    report=classification_report(truth,pred,labels=labels,target_names=names,zero_division=0,output_dict=True)
    report_text=classification_report(truth,pred,labels=labels,target_names=names,zero_division=0)
    precision,recall,f1,support=precision_recall_fscore_support(truth,pred,labels=labels,zero_division=0)
    accuracy=accuracy_score(truth,pred); cm=confusion_matrix(truth,pred,labels=labels)
    out=Path(a.results); out.mkdir(parents=True,exist_ok=True)
    (out/'classification_report.txt').write_text(f'Accuracy: {accuracy:.6f}\n\n{report_text}',encoding='utf-8')
    (out/'confusion_matrix.txt').write_text(str(cm),encoding='utf-8')
    metrics={'checkpoint':str(checkpoint),'class_to_idx':expected,'accuracy':float(accuracy),
             'per_class':{name:{'precision':float(precision[i]),'recall':float(recall[i]),'f1':float(f1[i]),'support':int(support[i])} for i,name in enumerate(names)},
             'summary':report['macro avg'] | {'weighted_avg':report['weighted avg']},'confusion_matrix':cm.tolist()}
    (out/'evaluation_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    import matplotlib.pyplot as plt
    cm=confusion_matrix(truth,pred,labels=[0,1]); fig,ax=plt.subplots(); ax.imshow(cm,cmap='Blues'); ax.set(xticks=[0,1],yticks=[0,1],xticklabels=names,yticklabels=names,xlabel='Predicted',ylabel='Actual');
    for i in range(2):
        for j in range(2): ax.text(j,i,str(cm[i,j]),ha='center',va='center')
    fig.tight_layout(); fig.savefig(out/'confusion_matrix.png'); plt.close(fig); print(f'Accuracy {accuracy:.4f}\n{report_text}')

if __name__=='__main__': main()
