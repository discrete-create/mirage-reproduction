import argparse
from assets import ROOT,LAYERS
from fit import read_condition,readouts,VIEWS
p=argparse.ArgumentParser()
p.add_argument('--model',required=True)
a=p.parse_args()
folder=ROOT/'fit'/a.model
folder.mkdir(parents=True,exist_ok=True)
for layer in LAYERS[a.model]:
    train={v:read_condition(a.model,'fit',v,[f'r{layer}']) for v in VIEWS}
    # Only fit/read the model here. The final calibration metrics are obtained
    # separately in fit.py from the actual calibration set.
    _,_,stats=readouts(train,train,layer,folder)
    print(a.model,'prefit',layer,stats['AUROC_MD'],stats['AUROC_LR'],flush=True)
