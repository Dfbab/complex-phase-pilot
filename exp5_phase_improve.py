# -*- coding: utf-8 -*-
"""实验5：相位/复数位置编码改进 — RoPE 基频扫描、可学习复频率、相位嵌入
任务同实验3：周期8随机模式（符号0..3可重复）；训练固定L=64，测试64/128/256/512/1024。
"""
import os, json, math, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = os.path.dirname(os.path.abspath(__file__))
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
VOCAB = 32; PERIOD = 8

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if DEV=='cuda': torch.cuda.manual_seed_all(s)

def make_batch(B, L, g):
    pat = torch.randint(0, 4, (B, PERIOD), generator=g)
    off = torch.randint(0, PERIOD, (B, 1), generator=g)
    idx = (torch.arange(L).unsqueeze(0) + off) % PERIOD
    return torch.gather(pat, 1, idx)

def apply_rope(x, pos, freqs):
    # x: (B,H,T,D), freqs: (D/2,)
    half = x.shape[-1]//2
    ang = pos.float()[:, None] * freqs[None, :]
    cos = ang.cos()[None, None]; sin = ang.sin()[None, None]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1*cos - x2*sin, x1*sin + x2*cos], dim=-1)

class PhasePE(nn.Module):
    """相位嵌入：sum_j [sin(ω_j t), cos(ω_j t)] -> Linear(d) + 加到 token embedding 上"""
    def __init__(self, d, n_freq=16, learnable=True, grid16=False):
        super().__init__()
        self.n_freq = n_freq; self.learnable = learnable
        if grid16:
            w0 = torch.ones(n_freq) * (2*math.pi/16.0) * torch.arange(n_freq).float()
            # avoid zero? keep zero frequency constant
        else:
            # 初始频率跨越周期 64..1
            w0 = 2*math.pi * torch.logspace(0, -math.log10(64), n_freq)  # 2π .. 2π/64
        if learnable:
            self.omega = nn.Parameter(w0)
        else:
            self.register_buffer('omega', w0)
        self.proj = nn.Linear(2*n_freq, d)
    def forward(self, T, device):
        t = torch.arange(T, device=device).float()[:, None]
        ang = t * self.omega[None, :]
        feat = torch.cat([torch.sin(ang), torch.cos(ang)], dim=1)  # (T,2nf)
        return self.proj(feat)

class Block(nn.Module):
    def __init__(self, d, H, ffn, mode='rope', base=10000.0, learn_freq=False):
        super().__init__()
        self.H=H; self.d=d; self.mode=mode
        self.ln1=nn.LayerNorm(d); self.ln2=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d); self.proj=nn.Linear(d,d)
        self.fc1=nn.Linear(d,ffn); self.fc2=nn.Linear(ffn,d)
        half = (d//H)//2
        w0 = 1.0 / (base ** (torch.arange(0, half).float()/half))
        if learn_freq:
            self.freqs = nn.Parameter(w0)
        else:
            self.register_buffer('freqs', w0)
    def forward(self, x, pos):
        B,T,D=x.shape
        h=self.ln1(x)
        qkv=self.qkv(h).view(B,T,3,self.H,D//self.H).permute(2,0,3,1,4)
        q,k,v=qkv[0],qkv[1],qkv[2]
        if self.mode in ('rope','rope_learn'):
            q=apply_rope(q,pos,self.freqs); k=apply_rope(k,pos,self.freqs)
        att=(q@k.transpose(-2,-1))/math.sqrt(D//self.H)
        mask=torch.triu(torch.ones(T,T,device=x.device),1).bool()
        att=att.masked_fill(mask,float('-inf')).softmax(-1)
        y=(att@v).transpose(1,2).reshape(B,T,D)
        x=x+self.proj(y)
        x=x+self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x

class TinyGPT(nn.Module):
    def __init__(self, mode='rope', base=10000.0, d=128, layers=2, H=4, ffn=256, learn_freq=False,
                 phase_grid=False, phase_learn=True):
        super().__init__()
        self.mode=mode; self.d=d
        self.emb=nn.Embedding(VOCAB,d)
        self.phase = None
        if mode=='phase':
            self.phase = PhasePE(d, n_freq=16, learnable=phase_learn, grid16=phase_grid)
        self.blocks=nn.ModuleList([Block(d,H,ffn,mode,base,learn_freq) for _ in range(layers)])
        self.ln=nn.LayerNorm(d); self.head=nn.Linear(d,VOCAB)
    def forward(self,x):
        B,T=x.shape; h=self.emb(x)
        if self.phase is not None:
            h = h + self.phase(T, x.device)[None]
        h=h*math.sqrt(self.d)
        pos=torch.arange(T,device=x.device)
        for b in self.blocks: h=b(h,pos)
        return self.head(self.ln(h))

def run(seed, name, steps=1500, batch=64, L=64, lr=1e-3):
    set_seed(seed); g=torch.Generator().manual_seed(1000+seed)
    kw={}
    if name.startswith('rope_b'): kw=dict(mode='rope', base=float(name[6:]))
    elif name=='rope_learn': kw=dict(mode='rope_learn', base=10000.0, learn_freq=True)
    elif name=='phase_learn': kw=dict(mode='phase', phase_learn=True, phase_grid=False)
    elif name=='phase_grid16': kw=dict(mode='phase', phase_learn=False, phase_grid=True)
    model=TinyGPT(**kw).to(DEV)
    nparam=sum(p.numel() for p in model.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=0.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
    for step in range(steps):
        seq=make_batch(batch,L+1,g).to(DEV); x,y=seq[:,:-1],seq[:,1:]
        opt.zero_grad(); loss=F.cross_entropy(model(x).reshape(-1,VOCAB), y.reshape(-1)); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); sched.step()
    model.eval(); res=dict(params=nparam)
    for testL in [64,128,256,512,1024]:
        gt=torch.Generator().manual_seed(9999); c=t=0
        with torch.no_grad():
            for _ in range(15):
                seq=make_batch(64,testL+1,gt).to(DEV); x,y=seq[:,:-1],seq[:,1:]
                ok=model(x).argmax(-1)==y; c+=ok.sum().item(); t+=ok.numel()
        res[f'acc_L{testL}']=c/t
    return res

if __name__=='__main__':
    names=['rope_b100','rope_b1000','rope_b10000','rope_b100000','rope_learn','phase_learn','phase_grid16']
    out={}
    for name in names:
        t=time.time(); r=run(0,name,steps=1500)
        print(f'[Exp5] {name}: '+' '.join(f'L{L}={r[f"acc_L{L}"]:.3f}' for L in [64,128,256,512,1024])+f' params={r["params"]} ({time.time()-t:.0f}s)', flush=True)
        out[name]={'0':r}
    rp=os.path.join(OUT,'results.json'); res=json.load(open(rp,encoding='utf-8')) if os.path.exists(rp) else {}
    res['exp5']=out; json.dump(res,open(rp,'w',encoding='utf-8'),ensure_ascii=False,indent=1)
    print('DONE')
