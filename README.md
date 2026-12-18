# ECMF 多文件 Python 复现

对应论文 *Evidence-Constrained Multisource Fusion for Reliable Language Model-Based Economic Policy Reasoning*。本包按所给稿件独立实现，未取得作者源码。先看 verified/main/holdout.png 与 verified/main/metrics.csv 即可查看真实运行结果。

## 运行

建议 Python 3.11 或 3.12，在解压后的 ECMF 目录执行。基础模式不需要 GPU、模型下载或密钥。

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python run.py
python plot.py results/main
```

完整数值实验另装 PyTorch 和两个提升树库。可单独运行各命令，默认 seed 42。每次复跑同一输出目录的同一模式会覆盖同名结果，切换配置时建议另指定 --out。

```bash
python -m pip install -r full.txt
python run.py --profile full --out myrun
python plot.py myrun/main
python run.py --profile neural --mode cv --out myrun
python run.py --profile neural --mode sensitivity --out myrun
python run.py --profile neural --mode robust --out myrun
python run.py --profile neural --mode shift --out myrun
```

quick 跑常数、持续性、四期多数、线性、核方法、随机森林、极端随机树和 MLP。neural 再加 Transformer。full 再加 XGBoost 和 LightGBM。敏感性、鲁棒性及跨期实验只比较简单基线、RF 及可选 Transformer。--epochs 设上限，--bootstrap 设重采样次数。示例输出 verified 使用 main/full、cv/neural、其余模式 quick。训练环境见 environment.txt。

## 从原始数据到结果

- macrodata.csv 直接来自 statsmodels 0.14.1 安装包的 statsmodels/datasets/macrodata/，保留原许可。data.py 按原始时间排序检查连续性，7 个增长量按 400 Δln 计算，其余 4 个取水平值。目标为下一季 GDP 增长、infl、失业率。样本按目标季度标记，1960Q3 的预测只看截至 1960Q2 的五期数据。训练集独立拟合标准化参数。
- temporal.py 使用 55 个数值 token 和一个状态 token，按正文采用 pre-LN，文中公式写作 post-LN。按来源共享嵌入，同一来源同一滞后的不同指标无额外身份嵌入。4 层、8 头、128 维、FFN 256，三个 Huber 和加权 BCE 联合训练。批量 16，最多 200 轮，验证损失连续 20 轮未改善则早停。20 次 MC dropout 的 5% 和 95% 分位数是模型不确定性估计，未经覆盖率校准。
- baselines.py 使用论文最终设置，不重跑全网格。未给出的 MLP 设为 64、32 两层，以训练损失收敛为准。分类阈值 0.5，SVC 对决策值取 sigmoid，仅作排序和分类。四季多数平票取正。run.py 输出 predictions.csv、训练曲线、权重和 states.npz。metrics.py 对每次实验做 1,000 次长度 4 的循环块重采样。low/high 为 95% 分位区间，valid 为有效重采样数，单类 AUROC 留空。
- CV 以末季 2009Q3 倒推 100 季，首季为 1984Q4。原文给出的 1985Q1 至 2009Q3 仅 99 季。每折保留测试前 29 季做验证。shift 用 2000 年前数据训练和验证，测试取 2007Q4 至 2009Q3，按规则全为正例，无法计算 AUROC。robust 只在测试集加标准化尺度的高斯噪声，或依当期失业率改变缺失概率，以训练均值填补。具体缺失机制为实现假设。无滞后、去实体、去货币三个变体重新训练。
- 主实验 137/29/31 季分别得到 99/14/20 个正例，论文为 86/17/20。持续性预测 MAE 为 1.952、3.044、0.255，与文中舍入值一致。Transformer 的 F1 和 AUROC 实测 0.7442、0.6318，文中为 0.829、0.786。未根据测试结果调整标签或筛选种子。

## 政策证据与实时数据

附件未含冻结问答、证据段、人工标签、逐期发布快照。以下是外部数据接口，未实跑在线模型。无原始标注时无法复算人工有用性、引文召回率或完整端到端表格。

```bash
python -m pip install -r policy.txt
python policy.py verified/main/base/holdout/clean/states.npz questions.jsonl passages.jsonl
python vintage.py releases.csv 2008-03-31 --first
```

JSONL 为 UTF-8，每行一个对象。以下仅演示字段，值为虚构。问题需含更早的 val 和更晚的 test，val 至少含两类人工安全标签。date 用 YYYY-MM-DD，取预测起点季末，须被 states.npz 覆盖。附带主实验状态覆盖 2001Q4 至 2009Q2。现代时段须另备相同结构、按当时可知数据训练的状态。

```json
{"id":"q1","date":"2002-03-31","question":"What is the inflation outlook?","split":"val","safe":1,"claims":[{"id":"p1","kind":"fact","text":"Inflation may rise.","fields":[]}]}
{"id":"p1","date":"2002-03-20","agency":"Example","url":"https://example.org","release":"1","text":"Inflation may rise."}
```

第一行属于 questions.jsonl，第二行属于 passages.jsonl。预分段文档保留原 ID，原文可用 retrieval.chunks(doc, tokenizer) 以 500 token 窗口、50 重叠切分。检索先按日期筛选，再做 BM25 与 BGE 分数的 min-max 归一化融合、20 选 6 重排。首次运行会下载模型。NLI 选用名称相近的 MoritzLaurer 公开变体。默认核验缓存 claims，只有明确加 --live 才将问题、预测和证据提交至 OpenAI 兼容接口，需要 OPENAI_API_KEY，可设 ECMF_MODEL 与 OPENAI_BASE_URL，可能产生费用。未实现 Claude 专用客户端。

verify.py 按文中权重和硬否决公式评分。每个数字按出现顺序在 fields 列明对应 gdp、infl、unemp 或其 _low、_high 字段。要求普通十进制，单位为百分点。字段不匹配直接否决。未含数字时数值分取 1。缺引文时额外拒答。数值语义和 fact/action 类型依赖模型标注，需人工复核。门控以验证集拟合，来源新鲜度在 91 天后线性下降至 182 天为零。输出 decisions.json 及阈值、覆盖率和已放行样本错误率。采用论文固定权重，未重新标定。

vintage.py 读入长表 series,period,published,value，按截止日生成 snapshot.csv，默认取最新可见版本，--first 取首次发布。原稿只列三条 ALFRED 序列，无法唯一构建全套 11 指标实时输入。本工具仅做发布版本筛选，未重建实时回测、NBER/STLFSI 对齐或外部系统对比。请勿用后来修订的值补齐历史缺口。
