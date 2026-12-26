# complex-phase-pilot

> 从「虚数空间」到「相位网格」：一组在消费级显卡（RTX 4060 Laptop 8G）上完成的小规模可控实验。
> 作者：张阳飞 (Dfbab) 与 宇歌 (Yuge)

## 这个仓库在研究什么

一个朴素的问题：**给神经网络加上复数 / 相位，能不能让它在更小的空间里学到更长的规律？**

我们做了 7 组小实验 + 4 条数学命题/反例，结论可以压缩成一句话：

> **相位是一种有用的坐标系，但不是免费容量；当目标周期与相位网格的谐波对齐时，长度外推可以接近完美。**

## 主要结论

| 实验 | 内容 | 结论 |
|---|---|---|
| 1 | 周期外推：实数 MLP vs 相位输入/复数 MLP | 相位输入把外推 MSE 从 10.04 降到 1e-4 量级；起作用的是**相位坐标**，不是复数权重 |
| 2 | 全息叠加记忆：实数 HRR vs 复数相位绑定 | 同实数预算下容量曲线重合，复数不增加容量 |
| 3 | 小 Transformer 位置编码外推 | RoPE（复数旋转）在 2 倍长度上明显优于绝对位置编码，但 8 倍时仍退化 |
| 4 | 相位累加任务 | 实数 GRU 满分长度外推；复数相位累加器优化难、相位误差随长度累积 |
| 5 | **相位网格 PE** | 网格周期含任务基频（周期 8）时，16 倍长度仍 0.995；周期不整除（7 vs 64）则失效 |
| 6 | 混合周期 P∈{5,6,8,10,12} | 相位网格 120 优于 RoPE（0.687 vs 0.451），但可表示≠学得会 |
| 7 | Qwen2.5-0.5B + LoRA 消融 | 原生 RoPE 已能 100% 外推；相位网格没有额外增益（负结果） |
| 8 | 混合周期 P∈{5,6,7,8,10,12}（小 Transformer） | 扩大网格到 LCM=840 不提升；推断周期是瓶颈 |
| 9 | Qwen2.5-0.5B 混合周期 | 原生 RoPE 150 步即 100%；相位网格训练更久仍不如（负结果） |
| 10 | 告诉模型周期（period token） | Oracle 相位网格 L512 0.837 vs RoPE 0.500；周期推断是主要瓶颈 |

数学上我们给出并数值校验了 4 条命题：

1. 复数线性层 = 带旋转约束的实 2×2 分块矩阵（不是更大容量）；
2. 位置特征以 P0 为周期 ⇒ 输出以 P0 为周期；目标周期 P 精确拟合需 **P | P0**（反例：7 vs 64，不可解释方差 0.8499）；
3. 相位误差累积界：`T* ≈ (π/8)/||δ||∞`；
4. 同实数自由度下全息容量相同（real d=512 ≈ complex d=256）。

完整推导、数据表和图表见 **[REPORT.md](REPORT.md)**；后续实验规划见 **[ROADMAP.md](ROADMAP.md)**。

## 图表

| 图 | 对应实验 |
|---|---|
| ![exp1-2](result.png) | 实验 1（周期外推）与实验 2（全息记忆容量） |
| ![exp3-4](result2.png) | 实验 3（小 Transformer 位置编码）与实验 4（相位累加） |
| ![exp5](result3.png) | 实验 5（相位网格 PE 与谐波条件） |
| ![exp8-9](result4.png) | 追加实验 8/9（未知/混合周期，含周期 7） |

## 复现

环境：Python 3.13 + PyTorch 2.13（CUDA），RTX 4060 Laptop 8G 即可；实验 7 需要 `transformers` + `peft`，模型为 `Qwen/Qwen2.5-0.5B-Instruct`。

```bash
pip install -r requirements.txt

python exp_complex.py          # 实验 1 + 2
python exp3_transformer.py     # 实验 3
python exp4_selected.py        # 实验 4
python exp5_phase_improve.py   # 实验 5
python exp5_grid_ext.py        # 实验 5 扩展 + 周期 7 对照
python exp6_mixed_period.py    # 实验 6
python exp7_llm_phase.py --steps 150 --seeds 0,1 --save   # 实验 7（可用 MODEL_PATH 覆盖模型路径）
python exp8_unknown_period.py  # 实验 8 混合周期（含7）
python exp9_llm_mixed.py --steps 150 --seeds 0 --save  # 实验 9 Qwen 混合周期
python exp10_oracle_period.py  # 实验 10 period token / Oracle 相位网格
python math_verify.py          # 数学命题数值校验
python plot_results.py && python plot_results2.py && python plot_results3.py && python plot_results4.py
```

结果写入同目录的 `results.json` / `math_verify.json`，图表为 `result*.png`。

## 声明

- 这是小规模、合成任务上的 pilot 实验，不是大模型训练配方；所有数字均为本机实测。
- 实验 7 是负结果：相位网格在 Qwen2.5-0.5B 的简单周期任务上没有增益。我们保留并开源负结果。
- 仓库不含任何个人/公司数据、账号或私密信息；实验脚本中的模型路径可通过 `MODEL_PATH` 环境变量替换。

## License

MIT License，见 [LICENSE](LICENSE)。
