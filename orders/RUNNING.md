# 公开数据核验和仿真依赖

## 从逐局记录复算

在仓库根目录运行 `python3 orders/verify.py`。脚本读取已发布的 CSV，检查 76 个入口文件、2,016 个唯一执行键、252 个基础场景、两站配对、C2 对照及独立重审覆盖，并输出各批次和 V1 分题成绩。此步骤只用标准库，不能替代对原始轨迹的物理重积分。

[逐局表](review/tables/逐局.csv) 用 `name + case + site` 标识一次运行。按 `case` 去重得到布局数。甲、乙站分别为 cedar、opal。level 从 1 到 3，win 为整单成败，correct 为终态正确归属件数，sim_s 和 wall_s 分别为模拟与单局墙钟秒数。path、rel、收据目录是原档案的关联键。策略入口和原包散列的区别见[版本说明](policies/README.md)。

|split|范围|次数|
|---|---|---:|
|blind|五题首筛及 C4 三件扩展|864|
|confirm、third|V1 两批新作者和新场景|576|
|transfer、local|揭盲后另行登记的专项|576|

## 带外部资源的本地仿真

以下命令在 orders 目录运行。实验使用 Linux x86_64、Python 3.12、[Python 依赖](requirements.txt)、g++、Bubblewrap 和 libzstd。请在独立虚拟环境中安装依赖。只在本机离线仿真，使用自己信任的策略。实验机的会话调度器、开发工具挂载和本地绝对路径已从公开运行入口移除。

|位置|需要自行准备的对应资产|
|---|---|
|station/cedar 与 station/opal|各自的 assets/original、assets/hand、factory.json 和 joint.csv，含 xarm7_original_xhand.urdf、xhand_right.urdf 及引用网格|
|station/cedar、station/opal|前者需 calib.json，后者需 geometry.npz|
|control、control/cameras/cedar、control/cameras/opal|三处各需相应 calib.json，最后一处还需 geometry.npz|
|各程序独立工作副本|按[版本表](policies/versions.csv)的 modules 放入自编模块，共享模块放到入口同目录。按 external_files 与 local_kinematics 补齐外部资源。策略目录内的文件必须在隔离进程中可读|

配齐资源后可运行以下示例。C1G1n2 需要把对应的 setup.npz 放在其 bundle 目录。示例生成一份新工单，结果不计入首筛或确认。

```bash
python3 -B judge/test_judge.py
python3 - <<'PY'
from pathlib import Path
from station import plant
import json
case = dict(id="demo-C1-001", s=plant.scene("C1", 3333, 13))
Path("case.json").write_text(json.dumps(case))
PY
python3 -B control/run.py case.json cedar 1 policies/C1G1n2 output/cedar
python3 -B control/run.py case.json opal 1 policies/C1G1n2 output/opal
python3 -B judge/recheck.py output/cedar
python3 -B judge/physical_recheck.py output/opal
```

发布前在原机独立副本中补回对应外部资源，22 项裁判测试通过，上述 C1 两站示例均完成，分别用时 9.383 模拟秒。首次用指向隔离目录外的符号链接时工作进程读不到 setup.npz，改为将文件放入程序目录后通过。

[原机 34 项重部署记录](release/validation/XHandOrders.csv)使用含外部资产的本地包。12 项实测计时的成败全部一致，11 项逐拍一致。保留原时序的 14 项逐拍一致。其余 8 项是改变条件的诊断。
