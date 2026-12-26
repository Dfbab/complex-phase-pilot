# -*- coding: utf-8 -*-
import json, statistics as st
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei']; plt.rcParams['axes.unicode_minus']=False
d=json.load(open('results.json',encoding='utf-8'))
fig,ax=plt.subplots(1,2,figsize=(13,5))
# Exp3
Ls=[64,128,256,512]; x=np.arange(len(Ls))
modes=[('none','无位置编码','#999','o-'),('learned','可学习绝对位置','#d62728','s-'),('sin','正弦绝对位置','#ff7f0e','^-'),('rope','RoPE（复数旋转）','#1f77b4','D-')]
for key,label,c,style in modes:
    mean=[]; sdv=[]
    for L in Ls:
        v=[d['exp3'][key][s][f'acc_L{L}'] for s in d['exp3'][key]]
        mean.append(np.mean(v)); sdv.append(np.std(v)/max(1,np.sqrt(len(v))))
    ax[0].errorbar(x,mean,yerr=sdv,color=c,fmt=style,label=label,capsize=3)
ax[0].set_xticks(x); ax[0].set_xticklabels([str(l) for l in Ls]); ax[0].set_ylim(0.35,1.0)
ax[0].set_xlabel('测试序列长度（训练固定 64）'); ax[0].set_ylabel('下一符号准确率')
ax[0].set_title('实验3：小 Transformer 位置编码 vs 长度外推'); ax[0].legend(fontsize=9); ax[0].grid(alpha=.25)
# Exp4
Ls2=[64,128,256,512,1024]; x2=np.arange(len(Ls2))
def mean_of(name):
    vals=d['exp4'][name]; out=[]
    for L in Ls2:
        out.append(np.mean([vals[s][f'acc_L{L}'] for s in vals]))
    return out
series=[('GRU','实数 GRU (16k 参数)','#2ca02c','o-'),
        ('TinyTF','实数 Transformer (39k 参数)','#d62728','s-'),
        ('ComplexPhaseMul_rand','复数相位累加器·随机初始化 (32 参数)','#7f7f7f','^-'),
        ('ComplexPhaseMul_linspace','复数相位累加器·近似相位初始化 (32 参数)','#1f77b4','D-'),
        ('RealRot2D_linspace','实数 2D 旋转 RNN·同初始化 (32 参数)','#9467bd','x--')]
for name,label,c,style in series:
    if name in d['exp4']:
        ax[1].plot(x2,mean_of(name),style,color=c,label=label)
ax[1].set_xticks(x2); ax[1].set_xticklabels([str(l) for l in Ls2]); ax[1].set_ylim(0,1.05)
ax[1].set_xlabel('测试序列长度（训练固定 64）'); ax[1].set_ylabel('累计和 mod 8 准确率')
ax[1].set_title('实验4：相位累加任务（长程状态跟踪）'); ax[1].legend(fontsize=8,loc='lower left'); ax[1].grid(alpha=.25)
plt.tight_layout(); plt.savefig('result2.png',dpi=160)
print('saved result2.png')
