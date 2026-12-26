# -*- coding: utf-8 -*-
import math, json, numpy as np, torch
OUT = os.path.dirname(os.path.abspath(__file__))
res = {}
# 1) 复数线性层 = 实 2d x 2d 分块矩阵（同参数）
torch.manual_seed(0)
d_in, d_out = 8, 6
Wr = torch.randn(d_out, d_in); Wi = torch.randn(d_out, d_in)
z = torch.complex(torch.randn(4, d_in), torch.randn(4, d_in))
W = torch.complex(Wr, Wi)
out_c = (z @ W.t())
# 实 2d 分块： [Wr -Wi; Wi Wr] * [xr; xi]
xr, xi = z.real, z.imag
top = xr @ Wr.t() - xi @ Wi.t()
bot = xr @ Wi.t() + xi @ Wr.t()
out_r = torch.complex(top, bot)
res['block_equiv_max_err'] = float((out_c - out_r).abs().max())
res['params_complex'] = int(Wr.numel() + Wi.numel())
res['params_real_block'] = int(2*d_out * 2*d_in)  # dense real 2d x 2d block matrix (has 4 blocks)
# 注：块矩阵虽然是2d x 2d，但只有 Wr/Wi 两块独立（参数 2*din*dout），复线性层仍有 2*din*dout 自由度
# 2) 周期函数投影：P-periodic 目标能否被 P0-periodic 特征精确表示（在 lcm 长度上）
def project_residual(P, P0, n_trials=200, seed=0):
    rng = np.random.default_rng(seed)
    L = math.lcm(P, P0) if math.lcm(P, P0) < 20000 else P*P0
    fr = []
    t = np.arange(L)
    for _ in range(n_trials):
        base = rng.normal(size=P)
        f = base[t % P]
        # P0-periodic 空间：每个模 P0 余数一个自由度 -> 取每个余数的均值
        approx = np.zeros(L)
        for r_ in range(P0):
            mask = (t % P0) == r_
            approx[mask] = f[mask].mean()
        fr.append(((f-approx)**2).sum() / (f**2).sum())
    return float(np.mean(fr)), L

res['period_projection'] = {}
for P, P0 in [(8,16),(8,32),(8,64),(7,64),(7,120),(5,120),(6,120),(8,120),(10,120),(12,120)]:
    frac, L = project_residual(P,P0)
    res['period_projection'][f'{P}->{P0}'] = {'unexplained_frac': frac, 'lcm_len': L}

# 3) 全息记忆：同样实数预算下 实数d=512 vs 复数d=256（都是512个实数）
def hrr_real_acc(K, d, trials, g):
    accs=[]
    for _ in range(trials):
        keys = torch.randn(K,d,generator=g); keys = keys/keys.norm(dim=1,keepdim=True)
        vals = torch.randn(K,d,generator=g); vals = vals/vals.norm(dim=1,keepdim=True)
        M = torch.zeros(d)
        for i in range(K):
            M = M + torch.fft.irfft(torch.fft.rfft(keys[i])*torch.fft.rfft(vals[i]), n=d)
        correct=0
        for j in range(K):
            vh = torch.fft.irfft(torch.fft.rfft(M)*torch.conj(torch.fft.rfft(keys[j])), n=d)
            vh = vh/(vh.norm()+1e-9)
            if (vals@vh).argmax().item()==j: correct+=1
        accs.append(correct/K)
    return float(np.mean(accs))

def phase_complex_acc(K, d, trials, g):
    accs=[]
    for _ in range(trials):
        phi = torch.rand(K,d,generator=g)*(2*math.pi)
        kc = torch.complex(torch.cos(phi), torch.sin(phi))
        vc = torch.complex(torch.randn(K,d,generator=g), torch.randn(K,d,generator=g))
        vc = vc / vc.abs().norm(dim=1,keepdim=True)
        Mc = torch.zeros(d, dtype=torch.complex64)
        for i in range(K): Mc = Mc + kc[i]*vc[i]
        correct=0
        for j in range(K):
            vh = Mc*torch.conj(kc[j]); vh = vh/(vh.abs().norm()+1e-9)
            sims = (torch.conj(vh).unsqueeze(0)*vc).sum(dim=1).real
            if sims.argmax().item()==j: correct+=1
        accs.append(correct/K)
    return float(np.mean(accs))

g = torch.Generator().manual_seed(42)
res['memory_equal_real_budget'] = {}
for K in [16,32,64,128]:
    res['memory_equal_real_budget'][str(K)] = {
        'real_d512': hrr_real_acc(K,512,20,g),
        'cplx_d256': phase_complex_acc(K,256,20,g)}
    print(K, res['memory_equal_real_budget'][str(K)], flush=True)

# 4) 相位误差累积：δ 每步误差，8类判定边界 π/8，预测首次失稳长度
res['phase_error_bound'] = {str(delta): float((math.pi/8)/delta) for delta in [1e-3, 2e-3, 5e-3, 1e-2]}
json.dump(res, open(OUT+r'\math_verify.json','w',encoding='utf-8'), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
