# 复算和运行

在仓库根目录执行以下命令即可复核表格。使用 Python 3.12 标准库，无需 GPU、仿真环境或权重。

```bash
cd dispatch-a
python3 verify.py
```

脚本用 [48 局主测试](report/orders.csv)、[12 局复验](report/repeat.csv) 和 [896 条选择](report/choices.csv) 重算成功、件数、平均用时、按堆合并的重复均值及方法间的配对差。预期输出包含 `112 summary rows`。配对区间的抽样口径见[方法](methods.md)。公开版未包含原始物理状态、相机帧、设备标定、训练样本、控制程序包和模型权重。逐拍重判和原机全链路重跑需要这些材料。

## 使用自己的样本训练或微调

在独立的 Python 3.12 环境中安装 [依赖](requirements.txt)。原机使用 PyTorch 2.9.1 CPU。每行 JSON 对应一次有实跑结果的程序执行，包含下表字段。

|字段|取值|
|---|---|
|scene|唯一的基础堆编号。同堆各程序和各重复必须同池|
|role|train 或 val|
|success|整单成功布尔值|
|sim_s|实际工单秒数|
|dispatch|[输入规范](schema/in.json)对应的对象，只放本次执行的候选，校准次数为 0|

```bash
python3 -m pip install -r requirements.txt
python3 train.py first.jsonl run-first
python3 train.py expanded.jsonl run-fine --init run-first
python3 train.py expanded.jsonl run-scratch
python3 rules.py dispatch_v1.json run-fine/model.json
```

上述三个 JSON 文件由使用者提供。训练会在新目录保存 best.pt、预处理、模型 JSON、曲线及训练摘要。模型只读取 dispatch 的数值特征。按堆划分由数据提供方完成，训练代码检查同一 scene 不跨训练和验证。

## 组装输入

[extract.py](extract.py) 接受工单字典、按颜色分组的世界坐标点云、双路深度图、关节和当前命令。点云与深度单位为米，关节和命令为弧度。点云应由已到达的同一帧转换。原机 RGB-D 标定和反投影由工位提供。

[dispatch.py](dispatch.py) 的 assemble 接受该摘要、已随机排序的静态卡列表、同序的独立校准记录列表及预算 k。卡片包含 requires、hard_checks、applicability_claims、recovery。校准记录结构见输入规范。公开程序不会访问原机文件。推理时，在单个 dispatch 文件内放入各候选，输出按 [输出规范](schema/out.json) 返回一个槽号。无候选时输出 null 并以状态 2 退出。校验使用 Python 断言，请保留默认运行模式。命令行只提供本地推理，原机的进程隔离和控制器启动由实验平台管理。
