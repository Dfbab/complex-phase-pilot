# -*- coding: utf-8 -*-
import sys, os, json, math, time, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp5_phase_improve as m
DEV=m.DEV
class PhasePE2(nn.Module):
    def __init__(self, d, n_freq=16, period=64):
        super().__init__()
        self.register_buffer('omega', (2*math.pi/period)*torch.arange(n_freq).float())
        self.proj=nn.Linear(2*n_freq,d)
    def forward(self,T,device):
        t=torch.arange(T,device=device).float()[:,None]
        ang=t*self.omega[None,:]
        return self.proj(torch.cat([torch.sin(ang),torch.cos(ang)],dim=1))

def batch_factory(P):
    def make(B,L,g):
        pat=torch.randint(0,4,(B,P),generator=g); off=torch.randint(0,P,(B,1),generator=g)
        idx=(torch.arange(L).unsqueeze(0)+off)%P
        return torch.gather(pat,1,idx)
    return make

def run(seed, kind, grid_period=16, task_period=8, steps=1500, batch=64, L=64, lr=1e-3):
    make=batch_factory(task_period)
    m.set_seed(seed); g=torch.Generator().manual_seed(1000+seed)
    if kind=='phase_grid':
        model=m.TinyGPT(mode='phase').to(DEV); model.phase=PhasePE2(128,16,grid_period).to(DEV)
    elif kind=='rope':
        model=m.TinyGPT(mode='rope',base=10000.0).to(DEV)
    nparam=sum(p.numel() for p in model.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=0.01); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
    for step in range(steps):
        seq=make(batch,L+1,g).to(DEV); x,y=seq[:,:-1],seq[:,1:]
        opt.zero_grad(); loss=F.cross_entropy(model(x).reshape(-1,m.VOCAB),y.reshape(-1)); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); sched.step()
    model.eval(); res=dict(params=nparam)
    for testL in [64,128,256,512,1024]:
        gt=torch.Generator().manual_seed(9999); c=t=0
        with torch.no_grad():
            for _ in range(15):
                seq=make(64,testL+1,gt).to(DEV); x,y=seq[:,:-1],seq[:,1:]
                ok=model(x).argmax(-1)==y; c+=ok.sum().item(); t+=ok.numel()
        res[f'acc_L{testL}']=c/t
    return res

if __name__=='__main__':
    t0=time.time(); out={}
    # save grid16 seed0..2, grid32 seed0, grid64 seed0..2
    for gp in [16,32,64]:
        out[f'phase_grid{gp}']={}
        for sd in ([0,1,2] if gp!=32 else [0]):
            r=run(sd,'phase_grid',grid_period=gp)
            out[f'phase_grid{gp}'][str(sd)]=r
            print(f'[Exp5ext] phase_grid{gp} s{sd}: '+' '.join(f'L{L}={r[f"acc_L{L}"]:.3f}' for L in [64,128,256,512,1024]), flush=True)
    # task period 7 (not harmonic with grid 64)
    for kind,gp in [('phase_grid',64),('rope',None)]:
        key=f'taskP7_{kind}'
        out[key]={'0':run(0,kind,grid_period=gp,task_period=7)}
        r=out[key]['0']; print(f'[Exp5ext] {key}: '+' '.join(f'L{L}={r[f"acc_L{L}"]:.3f}' for L in [64,128,256,512,1024]), flush=True)
    rp=os.path.join(m.OUT,'results.json'); res=json.load(open(rp,encoding='utf-8')) if os.path.exists(rp) else {}
    res['exp5_ext']=out; json.dump(res,open(rp,'w',encoding='utf-8'),ensure_ascii=False,indent=1)
    print('DONE',round(time.time()-t0,1),'s')
