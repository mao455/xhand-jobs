# 第三方材料与使用范围

- [AGenCode 实机版](https://github.com/Panda-Shawn/AGenCode/tree/65adc0951d15b13cf6f4c3e156bbbed5d1d75abd/tasks/dexterous_grasping_real_world)的原始抓取策略和相关文件在 sources/A1_author，保留[上游 MIT 许可](sources/A1_author/LICENSE)。本地 a1_arm.py 为仿真适配桥。整项工单由新作者独立研发。
- public/skills 包含 [RAX](https://github.com/robot-agent-exploration/rax/tree/4b577aa2ba0039ad01707ede236be9913274180e) 的 12 项技能说明。上游采用 Apache 2.0，见[许可](third_party/RAX-LICENSE.txt)与[声明](third_party/RAX-NOTICE.txt)。本地研发工具和工单裁判按 XHand 平台另行实现。
- xArm7、右 XHand 和安装几何来自已有实验机的仿真工作区。右手描述曾与 DexSuite dex-urdf-plus 提交 062bbd0cf95a7e70037837f123c241fa45a34973 比对，附其[许可](third_party/DexSuite-LICENSE.txt)。这些说明不代表所有第三方网格均采用相同许可。原始权利与适用条款保留给对应来源。
- 仅供本账号私有复核。公开再分发前应另行核对各资产的许可和研究数据使用范围。MuJoCo 与 Python 依赖按各自许可安装。
