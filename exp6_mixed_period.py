# -*- coding: utf-8 -*-
"""实验6：混合周期 in-context 任务（P∈{5,6,8,10,12} 每例随机）
测试相位网格（基周期120，32个谐波）vs RoPE vs 正弦绝对位置，训练L=64，外推到1024。
"""
import os, json, math, random, time, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp5_phase_improve as base
OUT = base.OUT; DEV = base.DEV; VOCAB = base.VOCAB
PERIODS = [5,6,8,10,12]

def set_seed(s): base.set_seed(s)

def make_batch(B, L, g, periods=PERIODS):
    # per-example random period from periods
    pi = torch.randint(0, len(periods), (B,), generator=g)
    P = torch.tensor(periods)[pi]  # (B,)
    maxP = max(periods)
    pat = torch.randint(0, 4, (B, maxP), generator=g)
    off = torch.randint(0, maxP, (B,), generator=g) % P
    t = torch.arange(L).unsqueeze(0)  # (1,L)
    idx = (t + off.unsqueeze(1)) % P.unsqueeze(1)  # (B,L)
    seq = torch.gather(pat, 1, idx)
    return seq, P

class PhaseGrid(nn.Module):
    def __init__(self, d, n_freq=32, period=120):
        super().__init__()
        self.register_buffer('omega', (2*math.pi/period)*torch.arange(n_freq).float())
        self.proj = nn.Linear(2*n_freq, d)
    def forward(self, T, device):
        t = torch.arange(T, device=device).float()[:, None]
        ang = t * self.omega[None, :]
        return self.proj(torch.cat([torch.sin(ang), torch.cos(ang)], dim=1))

class SinPE(nn.Module):
    def __init__(self, d):
        super().__init__(); self.d=d
    def forward(self, T, device):
        pe=torch.zeros(T,self.d,device=device)
        pos=torch.arange(T,device=device).float()[:,None]
        div=torch.exp(torch.arange(0,self.d,2,device=device).float()*(-math.log(10000.0)/self.d))
        pe[:,0::2]=torch.sin(pos*div); pe[:,1::2]=torch.cos(pos*div)
        return pe

def run(seed, arm, steps=1500, batch=64, L=64, lr=1e-3):
    set_seed(seed); g = torch.Generator().manual_seed(2000+seed)
    if arm.startswith('phase_grid'):
        gp = int(arm.replace('phase_grid',''))
        model = base.TinyGPT(mode='phase').to(DEV)
        model.phase = PhaseGrid(128, 32, gp).to(DEV)
    elif arm=='rope':
        model = base.TinyGPT(mode='rope', base=10000.0).to(DEV)
    elif arm=='sin_abs':
        model = base.TinyGPT(mode='sin').to(DEV)
    nparam=sum(p.numel() for p in model.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=0.01); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
    for step in range(steps):
        seq,P = make_batch(batch,L+1,g); seq=seq.to(DEV)
        x,y=seq[:,:-1],seq[:,1:]
        opt.zero_grad(); loss=F.cross_entropy(model(x).reshape(-1,VOCAB),y.reshape(-1)); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); sched.step()
    model.eval(); res=dict(params=nparam)
    for testL in [64,128,256,512,1024]:
        gt=torch.Generator().manual_seed(9999)
        c=t=0; c_late=t_late=0; per={p:[0,0] for p in PERIODS}
        with torch.no_grad():
            for _ in range(12):
                seq,P=make_batch(64,testL+1,gt); seq=seq.to(DEV); P=P.to(DEV)
                x,y=seq[:,:-1],seq[:,1:]
                ok=(model(x).argmax(-1)==y)
                c+=ok.sum().item(); t+=ok.numel()
                k=12
                c_late+=ok[:,k:].sum().item(); t_late+=ok[:,k:].numel()
                for p in PERIODS:
                    m=(P==p); per[p][0]+=ok[m].sum().item(); per[p][1]+=ok[m].numel()
        res[f'acc_L{testL}']=c/t; res[f'acc_late_L{testL}']=c_late/t_late
        res[f'per_L{testL}']={str(p):per[p][0]/per[p][1] for p in PERIODS}
    return res

if __name__=='__main__':
    t0=time.time(); arms=['phase_grid120','phase_grid64','rope','sin_abs']
    full={}
    for arm in arms:
        r=run(0,arm)
        print(f'[Exp6] {arm}: '+' '.join(f'L{L}={r[f"acc_L{L}"]:.3f}' for L in [64,128,256,512,1024]), flush=True)
        print('   per-period L1024:', {k:round(v,3) for k,v in r['per_L1024'].items()}, flush=True)
        full['0_'+arm]=r
    rp=os.path.join(OUT,'results.json'); res=json.load(open(rp,encoding='utf-8')) if os.path.exists(rp) else {}
    res['exp6']=full; json.dump(res,open(rp,'w',encoding='utf-8'),ensure_ascii=False,indent=1)
    print('DONE',round(time.time()-t0,1),'s')
