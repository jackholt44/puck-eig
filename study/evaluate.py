"""Complete enumeration on matched fixed probes and nested candidate banks."""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch
from scipy.special import entr, rel_entr

from train_exposure import ROOT, DATA, FITS, ARMS, read, digest
from puckeig.train import load, read_split
from puckeig.evaluation import TARGET, smooth
from puckeig.inference import predict
from puckeig.fast import Context, info
from puckeig.oracle import BayesianOracle
from puckeig.factorial import candidates
from puckeig.physics import peak_displacement_cm

GRID = np.array(list(product([0,2,5,10,15], [.5,1,1.5,2,3,5,6.5,8])))
FIELDS = "H EMI KL oracle_weight_H gap consistency I G fixed_puck before_KL after_KL after_loss cross_G H999 EMI999 KL999".split()
LOG2 = np.log(2.)
NAMES = [f"{d}-{a}-{s}" for d in DATA for a in ARMS for s in FITS]
OLD = [f"mono-{r}-400-{s}" for r in ("restricted","full") for s in (11,22,33)]


def setup(mode):
    global models, data, oracle, directory
    torch.set_num_threads(1)
    directory = ROOT/mode
    fresh = mode == "fresh"
    data = read("fresh") if fresh else read_split(Path("data/full"),"evaluation")
    oracle = BayesianOracle("continuous_full",400,"discretised")
    models = []
    for name in NAMES if fresh else OLD:
        path = (ROOT if fresh else Path("checkpoints/main"))/(name+".pt")
        model, meta = load(path)
        if fresh:
            assert meta["inputs"] == digest(ROOT/"inputs.json")
        models.append(model)


def menu(data,i):
    return np.vstack([GRID, *(candidates(data["extended"][i], x)
                              for x in ("familiar","precision"))])


def scores(before, w, after, entropy, h0):
    m = w @ after
    l = w @ entropy
    emi = entr(m).sum()/LOG2-l
    return h0-l, emi, emi + rel_entr(m,before).sum()/LOG2, m


@torch.inference_mode()
def evaluate(model, c, actions, joints, pa, pt):
    pred = predict(model,c,np.vstack([TARGET,actions]))
    before = pred[0]
    h0 = entr(before).sum()/LOG2
    old = np.log2(smooth(before))
    cache = model.pool(torch.Tensor(c[None]),torch.ones((1,1),dtype=torch.bool))
    out = np.empty((len(actions),len(FIELDS)))
    for start in range(0,len(actions),8):
        block = actions[start:start+8]
        rows = np.column_stack([np.repeat(block,400,axis=0),np.tile(oracle.centres,len(block))])
        logits = model.predict_from_pooled(*model.extend(cache,torch.Tensor(rows)),
                                          torch.Tensor(TARGET).expand(len(rows),-1))
        z = logits.numpy().reshape(-1,400,400).astype(float)
        z -= z.max(2,keepdims=True)
        p = np.exp(z)
        norm = p.sum(2,keepdims=True)
        p /= norm
        entropy = (np.log(norm[:,:,0])-np.einsum("bij,bij->bi",p,z))/LOG2
        np.multiply(p, .9999, out=z)
        z += .0001/400
        np.log2(z,out=z)
        z -= old
        for k, after in enumerate(p):
            j = start+k
            w = pred[j+1]
            h,e,kl,m = scores(before,w,after,entropy[k],h0)
            ix = np.argsort(-w,kind="stable")
            ix = ix[:np.searchsorted(w[ix].cumsum(),.999)+1]
            reduced = np.zeros_like(w)
            reduced[ix] = w[ix]/w[ix].sum()
            shortcut = scores(before,reduced,after,entropy[k],h0)[:3]
            s,t,joint,mi,margin,mass,ht = joints[j]
            gain = np.einsum("ij,ij",joint,z[k,s,t])
            prior = rel_entr(margin, smooth(before)[t]).sum()/LOG2
            fixed = pa[j] @ z[k] @ pt
            cross = gain
            if j < 40 and j%8 in (0,3):
                u,v,other = joints[j+3 if j%8==0 else j-3][:3]
                cross = np.einsum("ij,ij",other,z[k,u,v])
            out[j] = (h,e,kl,h0-mass@entropy[k,s],h-e,rel_entr(before,m).sum()/LOG2,
                      mi,gain,fixed,prior,mi+prior-gain,ht+prior-gain,cross,*shortcut)
    assert np.isfinite(out).all()
    return out


def episode(i):
    path = directory/f"{i}.npy"
    if path.exists():
        return
    c = data["context"][i]
    puck = data["pucks"][i]
    actions = menu(data,i)
    base = Context(oracle,c)
    joints = []
    for a in actions:
        s,t,j = base.joint(a)
        margin = j.sum(0)
        joints.append((s,t,j,info(j),margin,j.sum(1),entr(margin).sum()/LOG2))
    def kernel(a):
        return oracle.measurement_kernel(np.array([peak_displacement_cm(a[0],*puck)]),a[1])[0]
    pt = kernel(TARGET)
    pa = np.stack([kernel(a) for a in actions])
    values = np.stack([evaluate(model,c,actions,joints,pa,pt) for model in models])
    with path.with_suffix(".tmp").open("wb") as f:
        np.save(f,values)
    path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    mode = sys.argv[1]
    assert mode in ("fresh","original")
    dest = ROOT/mode
    dest.mkdir(exist_ok=True)
    start = time.time()
    names = NAMES if mode=="fresh" else OLD
    base = ROOT if mode=="fresh" else Path("checkpoints/main")
    signature = {name:digest(base/(name+".pt")) for name in names}
    signature["code"] = digest(Path(__file__))
    guard = dest/"inputs.json"
    if guard.exists():
        assert json.loads(guard.read_text()) == signature
    guard.write_text(json.dumps(signature,indent=2))
    with ProcessPoolExecutor(int(sys.argv[2]),initializer=setup,initargs=(mode,)) as pool:
        for n,_ in enumerate(pool.map(episode,range(700 if mode=="fresh" else 500))):
            if n%10==0:
                print(n+1,round(time.time()-start,1),flush=True)
