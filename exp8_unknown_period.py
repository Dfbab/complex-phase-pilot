# -*- coding: utf-8 -*-
"""实验8：未知/混合周期（含非谐波周期 7）——扩大相位网格到 LCM=840 能否覆盖？
P∈{5,6,7,8,10,12}，每例随机；训练 L=64，测试 64/128/256/512/1024。
对照：phase_grid120 (32谐波, 缺1/7) / phase_grid840 (169谐波, 含全部基频) / RoPE / sin_abs
"""
import os, sys, json, math, time, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp5_phase_improve as base
OUT = base.OUT; DEV = base.DEV; VOCAB = base.VOCAB
PERIODS = [5,6,7,8,10,12]

class PhaseGrid(nn.Module):
    def __init__(self, d, n_freq, period):
        super().__init__()
        self.register_buffer('omega', (2*math.pi/period)*torch.arange(n_freq).float())
        self.proj = nn.Linear(2*n_freq, d)
    def forward(self, T, device):
        t = torch.arange(T, device=device).float()[:, None]
        ang = t * self.omega[None, :]
        return self.proj(torch.cat([torch.sin(ang), torch.cos(ang)], dim=1))

def make_batch(B, L, g, periods=PERIODS):
    pi = torch.randint(0, len(periods), (B,), generator=g)
    P = torch.tensor(periods)[pi]
    maxP = max(periods)
    pat = torch.randint(0, 4, (B, maxP), generator=g)
    off = torch.randint(0, maxP, (B,), generator=g) % P
    t = torch.arange(L).unsqueeze(0)
    idx = (t + off.unsqueeze(1)) % P.unsqueeze(1)
    return torch.gather(pat, 1, idx), P

def run(seed, arm, steps=1500, batch=64, L=64, lr=1e-3):
    base.set_seed(seed); g = torch.Generator().manual_seed(2000+seed)
    if arm == 'phase_grid120':
        model = base.TinyGPT(mode='phase').to(DEV); model.phase = PhaseGrid(128, 32, 120).to(DEV)
    elif arm == 'phase_grid840':
        model = base.TinyGPT(mode='phase').to(DEV); model.phase = PhaseGrid(128, 169, 840).to(DEV)
    elif arm == 'rope':
        model = base.TinyGPT(mode='rope', base=10000.0).to(DEV)
    elif arm == 'sin_abs':
        model = base.TinyGPT(mode='sin').to(DEV)
    nparam = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for step in range(steps):
        seq, P = make_batch(batch, L+1, g); seq = seq.to(DEV)
        x, y = seq[:, :-1], seq[:, 1:]
        opt.zero_grad(); loss = F.cross_entropy(model(x).reshape(-1, VOCAB), y.reshape(-1)); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
    model.eval(); res = dict(params=nparam)
    for testL in [64,128,256,512,1024]:
        gt = torch.Generator().manual_seed(9999)
        c = t = 0; per = {p:[0,0] for p in PERIODS}; c_late = t_late = 0
        with torch.no_grad():
            for _ in range(12):
                seq, P = make_batch(64, testL+1, gt); seq = seq.to(DEV); P = P.to(DEV)
                x, y = seq[:, :-1], seq[:, 1:]
                ok = (model(x).argmax(-1) == y)
                c += ok.sum().item(); t += ok.numel()
                c_late += ok[:,12:].sum().item(); t_late += ok[:,12:].numel()
                for p in PERIODS:
                    m = (P == p); per[p][0] += ok[m].sum().item(); per[p][1] += ok[m].numel()
        res[f'acc_L{testL}'] = c/t
        res[f'acc_late_L{testL}'] = c_late/t_late
        res[f'per_L{testL}'] = {str(p): per[p][0]/per[p][1] for p in PERIODS}
    return res

if __name__ == '__main__':
    t0=time.time(); arms=['phase_grid840','phase_grid120','rope','sin_abs']; out={}
    for arm in arms:
        out[arm]={}
        for sd in [0,1]:
            r=run(sd,arm); out[arm][str(sd)]=r
            print(f'[Exp8] {arm} s{sd}: '+' '.join(f'L{L}={r[f"acc_L{L}"]:.3f}' for L in [64,128,256,512,1024]), flush=True)
            print('   per L1024:', {k:round(v,3) for k,v in r['per_L1024'].items()}, flush=True)
    rp=os.path.join(OUT,'results.json'); res=json.load(open(rp,encoding='utf-8')) if os.path.exists(rp) else {}
    res['exp8']=out; json.dump(res,open(rp,'w',encoding='utf-8'),ensure_ascii=False,indent=1)
    print('DONE', round(time.time()-t0,1),'s')
