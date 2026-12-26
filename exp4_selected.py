# -*- coding: utf-8 -*-
import sys, os, json, time, math, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp4_phase as m
OUT=m.OUT

def run_phase(seed, cls, init, steps=300, lr=1e-2):
    m.set_seed(seed); g=torch.Generator().manual_seed(500+seed)
    model=cls().to(m.DEV)
    if init is not None:
        with torch.no_grad(): model.theta.copy_(init.clone())
    opt=torch.optim.AdamW(model.parameters(), lr=lr)
    for step in range(steps):
        x,y=m.make_batch(128,64,g); opt.zero_grad(); loss=F.cross_entropy(model(x).reshape(-1,8), y.reshape(-1)); loss.backward(); opt.step()
    model.eval(); res=dict(params=sum(p.numel() for p in model.parameters()))
    for testL in [64,128,256,512,1024]:
        gt=torch.Generator().manual_seed(777); c=t=0
        with torch.no_grad():
            for _ in range(10):
                x,y=m.make_batch(64,testL,gt); ok=model(x).argmax(-1)==y; c+=ok.sum().item(); t+=ok.numel()
        res[f'acc_L{testL}']=c/t
    return res

if __name__=='__main__':
    t0=time.time(); out={}
    # GRU and TinyTF 3000 steps, 3 seeds
    for name in ['GRU','TinyTF']:
        out[name]={}
        for sd in [0,1,2]:
            r=m.run(sd,name,steps=3000); out[name][str(sd)]=r
            print(f'[Exp4] {name} s{sd}: '+' '.join(f'L{L}={r[f"acc_L{L}"]:.3f}' for L in [64,128,256,512,1024]), flush=True)
    # Complex phase accumulator: random init vs linspace init
    out['ComplexPhaseMul_rand']={}
    for sd in [0,1]:
        r=run_phase(sd, m.ComplexPhaseMul, torch.randn(8)*1.0, steps=300)
        out['ComplexPhaseMul_rand'][str(sd)]=r
        print(f'[Exp4] ComplexPhaseMul_rand s{sd}: '+' '.join(f'L{L}={r[f"acc_L{L}"]:.3f}' for L in [64,128,256,512,1024]), flush=True)
    out['ComplexPhaseMul_linspace']={}
    init=torch.linspace(0, 2*math.pi*7/8, 8)
    for sd in [0,1]:
        torch.manual_seed(sd); ini=init+torch.randn(8)*0.05
        r=run_phase(sd, m.ComplexPhaseMul, ini, steps=300)
        out['ComplexPhaseMul_linspace'][str(sd)]=r
        print(f'[Exp4] ComplexPhaseMul_linspace s{sd}: '+' '.join(f'L{L}={r[f"acc_L{L}"]:.3f}' for L in [64,128,256,512,1024]), flush=True)
    # 实数 2D 旋转（与复数相位数学等价）一次
    r=run_phase(0, m.RealRot2D, init+torch.randn(8)*0.05, steps=300)
    out['RealRot2D_linspace']={'0':r}
    print('[Exp4] RealRot2D_linspace s0: '+' '.join(f'L{L}={r[f"acc_L{L}"]:.3f}' for L in [64,128,256,512,1024]), flush=True)
    rp=os.path.join(OUT,'results.json'); res=json.load(open(rp,encoding='utf-8')) if os.path.exists(rp) else {}
    res['exp4']=out; json.dump(res, open(rp,'w',encoding='utf-8'), ensure_ascii=False, indent=1)
    print('DONE', round(time.time()-t0,1),'s')
