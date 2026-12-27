# XHand 四项工单复核与跨仿真交付

[一页摘要](delivery/一页摘要.md) · [本轮交付复核](delivery/交付复核.md) · [上轮四问复核](audit/四问复核.md) · [程序版本](policies/versions.csv) · [来源](../THIRD_PARTY.md)

**在这批仿真布局中，四项工单的源站程序直接换站就能完成任务。** A、B 两站各自实现工装、接触和成像，共用 MuJoCo 3.3.0、机器人资产和色标点云接口。两站间的交付率已到上限，无法用这批结果估计接手适配能挽回多少失败。

分装任务还可以比较速度。在 B 站 12 个标准布局上，接手后的最终版相对直接换站的源版，R、G 两组逐布局用时差的中位数分别为 −4.900 和 −2.642 仿真秒。继续留在 A 站开发也能缩短用时。两种开发投入不同，无法单独归因于访问 B 站。

## 如何读报告

|要核对的问题|材料|
|---|---|
|上轮如何分装、锁定、连续取还，换环境实际改变了什么|[四问复核](audit/四问复核.md) · [差异清单](audit/差异清单.csv)|
|两站执行了哪些版本，各自通过多少布局|[盲测矩阵](delivery/blind-矩阵.csv) · [按布局配对](delivery/blind-配对.csv) · [复核矩阵](delivery/复核/复核矩阵.csv)|
|同景速度差、首败与分单情况|[分组比较](delivery/复核/比较.csv) · [独立复算汇总](delivery/复核/checked/summary.csv)|
|为什么选这九组复验，重放与变摩擦的结果如何|[首筛记录](delivery/复核/首筛.md) · [复验统计](delivery/复核/复验统计.csv)|
|每份程序做了什么，花了多少开发成本|[交付复核第四节](delivery/交付复核.md) · [程序与开销](delivery/复核/程序与开销.csv)|
|是否先检查了物理和评分，旧程序为何差一拍|[资格评审](review/gate/REPORT.md) · [J3 资格样例](delivery/资格复查/说明.md) · [裁判检查](review/judge/REPORT.md)|
|工装、相机与接触模型如何定义|[工程简图](review/blueprint/README.md) · [工装与成像检查](review/fixture/REPORT.md) · [运动与接触检查](review/bench/REPORT.md)|

本轮 32 个开发会话共启动 340 次，消耗 424 张开发单。盲测 1,920 条计划中有 800 条引用已核实的相同运行。实际仿真 1,120 局，其中 896 局单单、224 局连续五单，合计 **2,016/2,016 单通过**。五单链按整链验收为 224/224。上轮的 200/216 条五单链另计。

每题只有 12 个标准布局和 4 个新件布局，所有组用同一批布局。J1 单次和五单从同一批布局另行开局。每个起点每题只有一位源站作者和一位目标站本地作者，接手和继续开发另计。R、G 共享开发工具，G 另有可选单抓程序。运行抽查未见调用该程序。尚未做每组至少三位独立作者的确认实验，也没有实机验证。

## 代码和规格

|工单|验收要点|控制器|
|---|---|---|
|[J1 档案取还](spec/J1.md)|扫码后归还到最初架位，连续五单逐单验收|[R](policies/J1R) · [G](policies/J1G)|
|[J2 零件分装](spec/J2.md)|八件按单分杯，逐件检查过杯口与最终归属|[R](policies/J2R) · [G](policies/J2G)|
|[J3 卡口换芯](spec/J3.md)|拆旧、装新、锁定，撤手后通过上拔及恢复检验|[R](policies/J3R) · [G](policies/J3G)|
|[J4 带件配送](spec/J4.md)|两件自由工件随托架出架、到位并留在槽内|[R](policies/J4R) · [G](policies/J4G)|

- A 站为 [cedar](field/cedar/MODEL.md)，B 站为 [opal](field/opal/MODEL.md)。[工位合同](spec/CONTRACT.md)、[尺寸](spec/实物事实.md)、[方向校正](spec/CLARIFY.md)和[装填生成器](spec/lots.py)给出共同条件。
- [主控](bridge/run.py)按 1,200 Hz 推进物理，60 Hz 发送位置目标。两路模拟 RGB-D 以 30 Hz 同步采集，延迟四个控制拍。策略读[公共接口](kit/INTERFACE.md)，独立[裁判](bridge/judge.py)计分。
- [版本表](policies/versions.csv)把 48 个快照映射到 28 套不同程序。`source` 是本目录下的相对路径，`orders` 是对应开发节点用单数，`code` 是原机完整运行包的散列，`policy_sha256` 是仓库中入口源码的散列。所有组的 P1 和 P4 均沿用各自 P0。
- P0 是 A 站源版，在 B 站直接跑代表零交互。P1、P4、final 分别为接手后第 1 单、第 4 单和最终快照。extra 是继续在 A 站开发的对照，native 是独立在 B 站开发的版本。

## 检查仓库

在仓库根目录执行。第一项只需 Python 标准库，用已发布的表格核对分母和源码散列。其余测试使用人工输入，无需机器人资产。验证环境为 Linux x86-64、Python 3.12，另需支持 C++17 的 `g++` 和 `c++`、`libzstd.so.1` 及可写的工作目录。

```bash
cd cross-sim
python3 -B tests/check_reports.py
python3 -m pip install -r requirements.txt
python3 -B tests/test_judge.py
python3 -B tests/signal_test.py
python3 -B review/analysis/test_analyze.py
```

裁判测试双跑 122 个正反例，信号测试检查双目读写和点云坐标，分析测试覆盖 10 项计分与缺测情况。表格检查只能验证公开汇总之间的一致性。原始数据复算所用的[分析器](review/analysis/README.md)和[复核代码](review/closing)还需要原机计划、冻结包和逐单记录。

## 运行新工单

[启动脚本](simulate.py)从外部读取机器人资料，按所选版本建立临时运行目录，在 B 站从原始几何重建碰撞和成像模型。设置 `XHAND_SPEC` 指向含以下文件的本机目录。每个模型目录只放指定的一个 URDF，网格保持 URDF 引用的相对路径。

```text
assets/original/xarm7_original_xhand.urdf
assets/hand/xhand_right.urdf
factory.json
```

`factory.json` 是以 `joint1` 至 `joint7` 为键的对象，每节含 `x`、`y`、`z`（米）和 `roll`、`pitch`、`yaw`（弧度）。两台相机的仓库配置为模拟设计值。

```bash
python3 -B simulate.py --spec "$XHAND_SPEC" --site A --group J1R --version P0 --seed 70695 --out runs/J1R
python3 -B simulate.py --spec "$XHAND_SPEC" --site B --group J2G --version final --seed 70696 --out runs/J2G
```

可加 `--variant` 生成新件，J1 可加 `--chain` 连做五单。默认按实际回调耗时调度，`--fixed` 用一拍延迟做诊断。每次指定尚不存在的输出目录，结果见其中的 `receipt.json`。这些命令会生成新仿真，机器负载可能影响时序。

仓库只收录源代码、方法文档、工程规格和汇总报告。原始图像、轨迹、逐单数据、开发日志、设备标定、厂商模型、第三方程序和完整复跑包留在实验机。历史报告里的原机路径用于定位归档。
