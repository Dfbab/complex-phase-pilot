# -*- coding: utf-8 -*-
"""虚数空间实验：复数/相位表征 vs 实数表征
Exp1 周期外推：实数MLP(raw t) / 实数MLP(相位特征 cos,sin) / 复数MLP(相位输入) / 复数MLP(实数输入)
Exp2 全息叠加记忆：实数HRR vs 复数相位绑定 的容量曲线
"""
import os, json, math, random, time
import numpy as np
import torch
import torch.nn as nn

OUT = os.path.dirname(os.path.abspath(__file__))
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(4)

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if DEV == 'cuda': torch.cuda.manual_seed_all(s)

# ---------------- Exp 1 models ----------------
class RealMLP(nn.Module):
    def __init__(self, in_dim=1, hidden=128, layers=3, out_dim=2):
        super().__init__()
        dims = [in_dim] + [hidden]*layers
        self.net = nn.Sequential(*sum([[nn.Linear(a,b), nn.Tanh()] for a,b in zip(dims[:-1], dims[1:])], []))
        self.head = nn.Linear(hidden, out_dim)
    def forward(self, x): return self.head(self.net(x))

class CLinear(nn.Module):
    def __init__(self, in_f, out_f):
        super().__init__()
        k = 1.0 / math.sqrt(in_f)
        self.Wr = nn.Parameter(torch.empty(out_f, in_f).uniform_(-k, k))
        self.Wi = nn.Parameter(torch.empty(out_f, in_f).uniform_(-k, k))
        self.br = nn.Parameter(torch.zeros(out_f))
        self.bi = nn.Parameter(torch.zeros(out_f))
    def forward(self, z):
        # 复数乘 + 复数偏置（偏置让隐单元轨迹成为偏心圆，径向激活才能产生谐波）
        W = torch.complex(self.Wr, self.Wi)
        return z @ W.t() + torch.complex(self.br, self.bi)

class ComplexMLP(nn.Module):
    """复数 MLP：线性层是复数乘（旋转+缩放），激活是 modReLU。输出 1 个复数单元（2 个实数自由度）。"""
    def __init__(self, hidden=96, layers=3):
        super().__init__()
        dims = [1] + [hidden]*layers
        self.lins = nn.ModuleList([CLinear(a,b) for a,b in zip(dims[:-1], dims[1:])])
        self.bias = nn.Parameter(torch.zeros(hidden) + 0.5)
        self.head = CLinear(hidden, 1)
    def forward(self, z):
        for i, lin in enumerate(self.lins):
            z = lin(z)
            r = z.abs()
            scale = torch.relu(r + self.bias[i]) / (r + 1e-8)
            z = z * scale
        return self.head(z)

def target(t):
    # periodic complex-valued signal, period 1
    t = t.reshape(-1)
    # 解析信号（只含正频率）：y = i*z^2 + 0.5*z^3, z=e^{i2πt}
    th = 2*math.pi*t
    yr = -torch.sin(2*th) + 0.5*torch.cos(3*th)
    yi =  torch.cos(2*th) + 0.5*torch.sin(3*th)
    return torch.stack([yr, yi], dim=-1)

def run_exp1(seed=0, steps=3000, batch=1024, lr=2e-3):
    set_seed(seed)
    # fixed train/OOD sets
    g = torch.Generator().manual_seed(123)
    t_tr = torch.rand(20000, 1, generator=g).to(DEV)
    t_ood = (1.0 + torch.rand(20000, 1, generator=g)).to(DEV)
    t_ood2 = (2.0 + torch.rand(20000, 1, generator=g)).to(DEV)
    y_tr, y_ood, y_ood2 = target(t_tr), target(t_ood), target(t_ood2)
    phase_tr = torch.complex(torch.cos(2*math.pi*t_tr[:,0]), torch.sin(2*math.pi*t_tr[:,0])).unsqueeze(1)
    phase_ood = torch.complex(torch.cos(2*math.pi*t_ood[:,0]), torch.sin(2*math.pi*t_ood[:,0])).unsqueeze(1)
    phase_ood2 = torch.complex(torch.cos(2*math.pi*t_ood2[:,0]), torch.sin(2*math.pi*t_ood2[:,0])).unsqueeze(1)
    raw_c_tr = torch.complex(t_tr[:,0], torch.zeros_like(t_tr[:,0])).unsqueeze(1)
    raw_c_ood = torch.complex(t_ood[:,0], torch.zeros_like(t_ood[:,0])).unsqueeze(1)
    raw_c_ood2 = torch.complex(t_ood2[:,0], torch.zeros_like(t_ood2[:,0])).unsqueeze(1)
    phase_cat_tr = torch.cat([torch.cos(2*math.pi*t_tr), torch.sin(2*math.pi*t_tr)], dim=1)
    phase_cat_ood = torch.cat([torch.cos(2*math.pi*t_ood), torch.sin(2*math.pi*t_ood)], dim=1)
    phase_cat_ood2 = torch.cat([torch.cos(2*math.pi*t_ood2), torch.sin(2*math.pi*t_ood2)], dim=1)

    specs = {
        'Real MLP (raw t)':      (lambda: RealMLP(1,128,3,2), lambda t: t, lambda: t, t_tr, t_ood, t_ood2, None),
        'Real MLP (phase cos/sin)': (lambda: RealMLP(2,128,3,2), lambda t: phase_cat_tr, lambda: phase_cat_ood, None, None, None, None),
        'Complex MLP (phase z=e^{i2πt})': (lambda: ComplexMLP(96,3), None, None, None, None, None, None),
        'Complex MLP (raw z=t+0i)': (lambda: ComplexMLP(96,3), None, None, None, None, None, None),
    }
    res = {}
    for name, spec in specs.items():
        set_seed(seed)  # same init seed per arm
        model = spec[0]().to(DEV)
        nparam = sum(p.numel() for p in model.parameters())
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        def fwd(t_or_z, is_complex):
            if is_complex:
                return model(t_or_z)
            return model(t_or_z)
        for step in range(steps):
            idx = torch.randint(0, len(t_tr), (batch,), device=DEV)
            opt.zero_grad()
            if name.startswith('Real MLP (raw'):
                xb = t_tr[idx]; pb = y_tr[idx]
                out = model(xb); loss = ((out - pb)**2).mean()
            elif name.startswith('Real MLP (phase'):
                xb = phase_cat_tr[idx]; pb = y_tr[idx]
                out = model(xb); loss = ((out - pb)**2).mean()
            elif 'phase' in name:
                xb = phase_tr[idx].unsqueeze(1) if phase_tr.dim()==1 else phase_tr[idx]
                pb = y_tr[idx]
                out = model(xb)  # complex (B,1)
                pred = torch.stack([out.real[:,0], out.imag[:,0]], dim=1)
                loss = ((pred - pb)**2).mean()
            else:
                xb = raw_c_tr[idx]
                pb = y_tr[idx]
                out = model(xb)
                pred = torch.stack([out.real[:,0], out.imag[:,0]], dim=1)
                loss = ((pred - pb)**2).mean()
            loss.backward(); opt.step()
        model.eval()
        def eval_mse(t, y):
            with torch.no_grad():
                if name.startswith('Real MLP (raw'):
                    out = model(t)
                elif name.startswith('Real MLP (phase'):
                    out = model(torch.cat([torch.cos(2*math.pi*t), torch.sin(2*math.pi*t)], dim=1))
                elif 'phase' in name:
                    z = torch.complex(torch.cos(2*math.pi*t[:,0]), torch.sin(2*math.pi*t[:,0])).unsqueeze(1)
                    out = model(z); out = torch.stack([out.real[:,0], out.imag[:,0]], dim=1)
                else:
                    z = torch.complex(t[:,0], torch.zeros_like(t[:,0])).unsqueeze(1)
                    out = model(z); out = torch.stack([out.real[:,0], out.imag[:,0]], dim=1)
                return ((out - y)**2).mean().item()
        id_mse = eval_mse(t_tr, y_tr)
        ood_mse = eval_mse(t_ood, y_ood)
        ood2_mse = eval_mse(t_ood2, y_ood2)
        # variance of targets for normalized MSE
        var = y_tr.var(dim=0).mean().item()
        res[name] = dict(params=nparam, id_mse=id_mse, ood_mse=ood_mse, ood2_mse=ood2_mse,
                         id_nmse=id_mse/var, ood_nmse=ood_mse/var, ood2_nmse=ood2_mse/var)
        print(f'[Exp1 seed{seed}] {name}: params={nparam} ID={id_mse:.4f} OOD1={ood_mse:.4f} OOD2={ood2_mse:.4f}', flush=True)
    return res

# ---------------- Exp 2: holographic superposition ----------------
def circular_bind(a, b):
    return torch.fft.irfft(torch.fft.rfft(a) * torch.fft.rfft(b), n=a.shape[-1])

def exp2(Ks, d_real=256, d_complex=256, d_complex_small=128, trials=30):
    g = torch.Generator().manual_seed(2026)
    out = {}
    for K in Ks:
        acc_real, acc_cplx, cos_real, cos_cplx = [], [], [], []
        acc_cplx_s, cos_cplx_s = [], []
        for _ in range(trials):
            # --- real HRR ---
            keys = torch.randn(K, d_real, generator=g); keys = keys / keys.norm(dim=1, keepdim=True)
            vals = torch.randn(K, d_real, generator=g); vals = vals / vals.norm(dim=1, keepdim=True)
            M = torch.zeros(d_real)
            for i in range(K): M = M + circular_bind(keys[i], vals[i])
            # query every stored key, decode value
            correct = 0; cs = []
            for j in range(K):
                v_hat = circular_bind(M, torch.roll(keys[j].flip(0), 1))  # correlation ~ convolution with reversed key (approx inverse)
                v_hat = v_hat / (v_hat.norm() + 1e-9)
                sims = vals @ v_hat
                if sims.argmax().item() == j: correct += 1
                cs.append(sims[j].item())
            acc_real.append(correct / K); cos_real.append(float(np.mean(cs)))
            # --- complex phase binding ---
            phi = torch.rand(K, d_complex, generator=g) * (2*math.pi)
            kc = torch.complex(torch.cos(phi), torch.sin(phi))
            vr = torch.randn(K, d_complex, generator=g); vi = torch.randn(K, d_complex, generator=g)
            vc = torch.complex(vr, vi); vc = vc / vc.abs().norm(dim=1, keepdim=True)
            Mc = torch.zeros(d_complex, dtype=torch.complex64)
            for i in range(K): Mc = Mc + kc[i] * vc[i]
            correct = 0; cs = []
            for j in range(K):
                v_hat = Mc * torch.conj(kc[j]); v_hat = v_hat / (v_hat.abs().norm() + 1e-9)
                sims = (torch.conj(v_hat).unsqueeze(0) * vc).sum(dim=1).real  # cosine-like
                if sims.argmax().item() == j: correct += 1
                cs.append(sims[j].item())
            acc_cplx.append(correct / K); cos_cplx.append(float(np.mean(cs)))
        # --- complex phase binding, half dim (same real-number memory budget as real d=256) ---
        for _ in range(trials):
            Kk = K; d = d_complex_small
            phi = torch.rand(Kk, d, generator=g) * (2*math.pi)
            kc = torch.complex(torch.cos(phi), torch.sin(phi))
            vr = torch.randn(Kk, d, generator=g); vi = torch.randn(Kk, d, generator=g)
            vc = torch.complex(vr, vi); vc = vc / vc.abs().norm(dim=1, keepdim=True)
            Mc = torch.zeros(d, dtype=torch.complex64)
            for i in range(Kk): Mc = Mc + kc[i] * vc[i]
            correct = 0; cs = []
            for j in range(Kk):
                v_hat = Mc * torch.conj(kc[j]); v_hat = v_hat / (v_hat.abs().norm() + 1e-9)
                sims = (torch.conj(v_hat).unsqueeze(0) * vc).sum(dim=1).real
                if sims.argmax().item() == j: correct += 1
                cs.append(sims[j].item())
            acc_cplx_s.append(correct / Kk); cos_cplx_s.append(float(np.mean(cs)))
        out[str(K)] = dict(
            real_acc=float(np.mean(acc_real)), real_cos=float(np.mean(cos_real)),
            complex_acc=float(np.mean(acc_cplx)), complex_cos=float(np.mean(cos_cplx)),
            complex_small_acc=float(np.mean(acc_cplx_s)), complex_small_cos=float(np.mean(cos_cplx_s)))
        print(f'[Exp2] K={K}: real acc={out[str(K)]["real_acc"]:.3f} cos={out[str(K)]["real_cos"]:.3f} | complex acc={out[str(K)]["complex_acc"]:.3f} cos={out[str(K)]["complex_cos"]:.3f}', flush=True)
    return out

if __name__ == '__main__':
    import time
    t0 = time.time()
    exp1 = {}
    for sd in range(3):
        exp1[str(sd)] = run_exp1(seed=sd, steps=3000)
    rp = os.path.join(OUT, 'results.json')
    results = json.load(open(rp, encoding='utf-8')) if os.path.exists(rp) else {}
    results['exp1'] = exp1
    json.dump(results, open(rp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('DONE', round(time.time()-t0,1), 's')
