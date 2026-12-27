# 单手多物体操作、散料分装与受约束取件

[一页摘要](一页摘要.pdf) · [完整中文报告](完整报告.md) · [六题同步图](review/atlas/README.md) · [76 份控制器](policies/README.md) · [逐局数据](review/tables/逐局.csv) · [复核与运行](RUNNING.md)

在固定工装和指定装料公差内，三轮 V1 共完成 **856/864** 单。程序在甲站研发后，冻结版本直接交给两站。乙站的 8 次失利都发生在第三轮换件。两站共用 MuJoCo 3.3.0，实际相机、接触和通信误差尚无同机实测依据。

|工单与要求|甲站 cedar|乙站 opal|整单完成|
|---|---:|---:|---:|
|[C1 配套件一次送达](station/C1.md)|72/72|72/72|144/144|
|[C2 成对样品临时抽检](station/C2.md)|72/72|72/72|144/144|
|[C3 巡回补料与换件](station/C3.md)|72/72|64/72|136/144|
|[A 散料分装与清箱](station/A.md)|72/72|72/72|144/144|
|[B 混放工具取用](station/B.md)|72/72|72/72|144/144|
|[C4 三件一次送达](station/C4.md)|72/72|72/72|144/144|

**怎样读这些数。** 每题每起点有三份独立 V1 提交，每轮每站使用 12 个新布局。两起点、两站及不同观测条件共用基础制造单。核心实验含五题首筛 712/720、三件首筛 144/144 和两轮确认 568/576。另有针对换件和清箱的复验 558/576。合计 252 个考核布局，2,016 次执行。240 个 C2 登记状态的另一条指令均成功，诊断分支单列。

**从结果查程序。** 在[逐局表](review/tables/逐局.csv)用 `name` 查[版本表](policies/versions.csv)。例如 [C3R1n3](policies/C3R1n3/policy.py) 在第三轮的乙站完成 5/12 单，随后新布局为 2/12。六位新作者在同一批新布局、两站合计 144/144。可对照[换件时的支撑轨迹](review/v1cross/README.md)、[分装末件](review/lastpiece/调查.md)及[照明干预](review/brightness/调查.md)。

- [工位与物理](station/物理复核.md) · [工件生成和装配](station/plant.py) · [三层观测](public/INTERFACE.md) · [双视角采集](control/vision.py)
- [执行循环](control/run.py) · [独立进程](control/worker.py) · [登记后分叉](control/twin_run.py) · [判据](judge/RULES.md) · [裁判](judge/referee.py) · [物理复核](judge/physical_recheck.py)
- [首筛预登记](control/protocol.md) · [开发与成本](review/tables/作者与成本.csv) · [分站结果](review/tables/分单元.csv) · [配对胜负](review/tables/配对.csv) · [全部失利](review/tables/异常及失利.csv) · [实际读取](review/deps/episodes.csv)
- [逐项重积分](judge/post/逐项复核.csv) · [原机重部署验证](release/validation/XHandOrders.csv) · [上游来源](../THIRD_PARTY.md)

在本目录运行 `python3 verify.py` 即可核对源码散列、配对覆盖和主要成绩，只用标准库。物理仿真另需机器人模型、几何、标定及相应策略资源。原机轨迹、日志和重部署包留在本地。
