# -*- coding: utf-8 -*-
"""实验10：告诉模型周期（period token）后，相位网格能否解决混合周期外推？
P∈{5,6,7,8,10,12}；序列第0个 token = 周期标记(4..9)，后面是周期模式重复。
对照：RoPE / 相位网格120 / 相位网格840 / Oracle相位网格(按给定P生成 sin/cos(2πkt/P), k=0..15)。
训练 L=64（含period token），测试64/128/256/512/1024。
"""
import os, sys, json, math, time, random
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp5_phase_improve as base
OUT=os.path.dirname(os.path.abspath(__file__)); DEV=base.DEV; VOCAB=base.VOCAB
PERIODS=[5,6,7,8,10,12]; PT_BASE=4

def make_batch(B, L, g):
    pi=torch.randint(0,len(PERIODS),(B,),generator=g); P=torch.tensor(PERIODS)[pi]
    maxP=max(PERIODS)
    pat=torch.randint(0,4,(B,maxP),generator=g)
    # positions 1..L-1
    idx=(torch.arange(L-1).unsqueeze(0)) % P.unsqueeze(1)
    seq=torch.gather(pat,1,idx)
    ptok=PT_BASE+pi  # 4..9
    seq=torch.cat([ptok.unsqueeze(1),seq],dim=1).long()
    return seq, P

class Grid(nn.Module):
    def __init__(self,d,nf,period):
        super().__init__(); self.register_buffer('omega',(2*math.pi/period)*torch.arange(nf).float()); self.proj=nn.Linear(2*nf,d)
    def forward(self,T,device):
        t=torch.arange(T,device=device).float()[:,None]; ang=t*self.omega[None,:]
        return self.proj(torch.cat([torch.sin(ang),torch.cos(ang)],1))
class Oracle(nn.Module):
    def __init__(self,d,nf=16):
        super().__init__(); self.nf=nf; self.proj=nn.Linear(2*nf,d)
    def forward(self,T,P,device):
        B=P.shape[0]; t=torch.arange(T,device=device).float()[None,:,None]  # 1,T,1
        k=torch.arange(self.nf,device=device).float()[None,None,:]
        ang=t*(2*math.pi*k/P[:,None,None].float())
        feat=torch.cat([torch.sin(ang),torch.cos(ang)],dim=-1)  # B,T,2nf
        return self.proj(feat)  # B,T,d

class Model(base.TinyGPT):
    def __init__(self, phase_kind='none'):
        super().__init__(mode='rope' if phase_kind in ('rope','grid120','grid840','oracle') else 'phase', base=10000.0)
        self.phase_kind=phase_kind
        if phase_kind=='grid120': self.grid=Grid(self.d,32,120).to(DEV)
        if phase_kind=='grid840': self.grid=Grid(self.d,169,840).to(DEV)
        if phase_kind=='oracle': self.oracle=Oracle(self.d,16).to(DEV)
        # remove unused learned phase from base if any
        self.phase=None
    def forward(self,x,P=None):
        B,T=x.shape; h=self.emb(x)
        if self.phase_kind=='grid120' or self.phase_kind=='grid840':
            h=h+self.grid(T,x.device)[None]
        elif self.phase_kind=='oracle':
            h=h+self.oracle(T,P,x.device) if P is not None else h+self.oracle(T,torch.full((B,),8,device=x.device),x.device)
        h=h*math.sqrt(self.d)
        pos=torch.arange(T,device=x.device)
        for blk in self.blocks: h=blk(h,pos)
        return self.head(self.ln(h))

def run(seed, arm, steps=1500, batch=64, L=64, lr=1e-3):
    base.set_seed(seed); g=torch.Generator().manual_seed(4000+seed)
    model=Model(arm).to(DEV)
    nparam=sum(p.numel() for p in model.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=0.01); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
    for step in range(steps):
        seq,P=make_batch(batch,L+1,g); seq=seq.to(DEV); P=P.to(DEV)  # need L+1 tokens to get L inputs+targets
        x,y=seq[:,:-1],seq[:,1:]
        opt.zero_grad(); loss=F.cross_entropy(model(x,P).reshape(-1,VOCAB),y.reshape(-1)); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); sched.step()
    model.eval(); res=dict(params=nparam)
    for testL in [64,128,256,512,1024]:
        gt=torch.Generator().manual_seed(9999); c=t=0; per={p:[0,0] for p in PERIODS}; cl=tl=0
        with torch.no_grad():
            for _ in range(12):
                seq,P=make_batch(64,testL+1,gt); seq=seq.to(DEV); P=P.to(DEV); x,y=seq[:,:-1],seq[:,1:]
                ok=(model(x,P).argmax(-1)==y)
                c+=ok.sum().item(); t+=ok.numel()
                cl+=ok[:,12:].sum().item(); tl+=ok[:,12:].numel()
                for p in PERIODS:
                    m=(P==p)[:,None].expand_as(ok); per[p][0]+=ok[m].sum().item(); per[p][1]+=m.sum().item()
        res[f'acc_L{testL}']=c/t; res[f'acc_late_L{testL}']=cl/tl
        res[f'per_L{testL}']={str(p):per[p][0]/per[p][1] for p in PERIODS}
    return res

if __name__=='__main__':
    t0=time.time(); arms=['rope_ptoken','grid120_ptoken','grid840_ptoken','oracle_ptoken']; out={}
    for arm in arms:
        kind=arm.replace('_ptoken','')
        r=run(0,kind); out[arm]={'0':r}
        print(f'[Exp10] {arm}: '+' '.join(f'L{L}={r[f"acc_L{L}"]:.3f}' for L in [64,128,256,512,1024]), flush=True)
        print('   per L1024:', {k:round(v,3) for k,v in r['per_L1024'].items()}, flush=True)
    rp=os.path.join(OUT,'results.json'); res=json.load(open(rp,encoding='utf-8')) if os.path.exists(rp) else {}
    res['exp10']=out; json.dump(res,open(rp,'w',encoding='utf-8'),ensure_ascii=False,indent=1)
    print('DONE',round(time.time()-t0,1),'s')
