# 研究方法与来源

本仓库收录首轮报告，以及后续跨仿真实验编写的控制程序、两套工位、验收工具和汇总报告。方法名称用于说明研发资源及比较口径。

- [RAX](https://github.com/robot-agent-exploration/rax/tree/4b577aa2ba0039ad01707ede236be9913274180e) 提供工作方式与技能材料。本实验另行适配了 XHand 环境、交互、提交及验收工具。
- [AGenCode](https://github.com/Panda-Shawn/AGenCode/tree/65adc0951d15b13cf6f4c3e156bbbed5d1d75abd/tasks/dexterous_grasping_real_world) 提供 G 组额外的单物体抓取起点。未恢复原作者的整套研发流程。[可选适配桥](cross-sim/kit/a1_arm.py)需要另行提供对应版本的上游代码和输入，路径为 `cross-sim/kit/sources/A1_author/`。仓库中的四项工单控制器可独立于此桥使用。
- [DexJoCo](https://github.com/brave-eai/dexjoco/tree/8d23b0fab23b17a58c4b55f3942e17013aaf8267) 的旧任务用于复核原服务的登记、排练和验收。旧任务结果不计入本轮。
- xArm7、右 XHand 与装配几何取自原机已有仿真工作区。实验使用 MuJoCo 3.3.0，未做实物部署。

仓库未打包上游项目代码、原厂模型、网格或设备标定值。运行依赖见[版本清单](cross-sim/requirements.txt)，外部模型的目录要求见[跨仿真运行说明](cross-sim/README.md)。
