# 数据报告

主测试为 8 个独立堆、6 份提交，共 48 次仿真。多种方法共用实跑结果。896 条选择不能作为 896 个独立样本。

|文件|内容|
|---|---|
|[summary.csv](summary.csv) · [contrasts.csv](contrasts.csv)|各预算和候选库的结果，网络相对各基线的净增、挽回和损失。saved_s 为对方用时减网络用时|
|[orders.csv](orders.csv) · [repeat.csv](repeat.csv) · [stability.csv](stability.csv)|主测试、噪声复验与同堆时差。author 为实验程序代号，first_complete_s 为整单首次满足全部条件的时刻|
|[choices.csv](choices.csv) · [predictions.csv](predictions.csv)|每次选择及每份程序预测的用时。first_s 为首单确认时间，observed_s 为结算时间|
|[programs.csv](programs.csv) · [pairs.csv](pairs.csv) · [diagnostic.csv](diagnostic.csv)|各程序、两两胜负及事后参考|
|[speed.csv](speed.csv) · [extra_calibration.csv](extra_calibration.csv)|命中最快程序的次数和相对零校准节省的秒数|
|[cost.json](cost.json)|复用、新增仿真、训练与登记的成本。并发进程墙钟相加会超过日历历时|
|[first.json](first.json) · [fine.json](fine.json) · [scratch.json](scratch.json)|首轮、微调、补齐后从头训练的损失曲线和元信息|
|[metrics.json](metrics.json) · [secondary.json](secondary.json)|机器可读汇总和附加分析|

seen 为四份训练已见提交，new 为两份完整留出的提交，mixed 为全部六份。k 表示每程序独立校准局数。mlp 为网络与相应预算下的校准规则，plain 仅用网络，history 为历史统计，nearest 为近邻。fixed 用全部训练行选择，paired 只用完整配对的训练堆选择。rule 是手工规则，uniform 为预先抽签，empty 去卡，shuffle 错配卡片。k=0 时 history 和 nearest 都按预登记抽签。

[工单用时](orders.png) · [校准预算](budgets.png) · [训练曲线](curves.png) · [复核方法](../RUN.md)
