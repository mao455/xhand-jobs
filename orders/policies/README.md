# 冻结控制器源码

这里收录六题的 76 份仿真控制器。每个目录中的 `policy.py` 都与对应冻结入口逐字节一致。要从某局结果找到源码，可用逐局表的 `name` 和 `policy` 两列匹配[版本表](versions.csv)，再打开该行的 `policy_path`。

| 任务 | 入口数 | 逐局记录数 | 入口示例 |
|---|---:|---:|---|
| A | 12 | 360 | [AG1n1](AG1n1/policy.py) |
| B | 10 | 240 | [BR1n1](BR1n1/policy.py) |
| C1 | 10 | 240 | [C1G1n1](C1G1n1/policy.py) |
| C2 | 10 | 240 | [C2R1n1](C2R1n1/policy.py) |
| C3 | 24 | 696 | [C3G1n3](C3G1n3/policy.py) |
| C4 | 10 | 240 | [C4R1n1](C4R1n1/policy.py) |

**两个散列的用途**

- `sha256` 对应公开入口文件的原始字节。路径从本目录算起。
- `policy` 对应完整冻结包。冻结时先按相对路径记录包中各文件的 SHA-256，再对该字典按键排序后的 Python `json.dumps(files, sort_keys=True).encode()` 求 SHA-256，清单本身不进入字典。公开副本省略了部分依赖，无法单凭本目录重算原包散列。
- 发布前逐份核对了冻结清单中的入口散列，重新计算了 76 份清单的包散列，并逐行比对全部 2,016 条记录。所有记录都能匹配。版本表的 `episodes` 表示匹配的记录数，包含同一版本在不同站点或批次的运行。

在本目录执行以下命令即可核验入口文件。此检查只用 Python 标准库。

```bash
python3 - <<'PY'
import csv
import hashlib
from pathlib import Path

with Path("versions.csv").open(encoding="utf-8", newline="") as stream:
    rows = list(csv.DictReader(stream))
assert len(rows) == len({row["name"] for row in rows}) == 76
for row in rows:
    entry = Path(row["policy_path"])
    assert hashlib.sha256(entry.read_bytes()).hexdigest() == row["sha256"], entry
print("通过核验的入口数", len(rows))
PY
```

**如何阅读依赖**

版本表的 `modules` 列收录从入口沿 Python 导入关系找到的本轮辅助源码，使用相对本目录的路径。相同内容的 [robot.py](shared/robot.py) 和 [geometry.py](shared/geometry.py) 各保留一份，分别有 41 和 2 个版本引用。其余同名模块按版本隔离。以 [AG1n1](AG1n1/policy.py) 为例，可接着看[感知](AG1n1/perception.py)、[规划](AG1n1/planner.py)和[夹持](AG1n1/grip.py)。

`python_packages` 列出逐版本的外部 Python 库，合计涉及 NumPy、SciPy 和 MuJoCo。`external_files` 列出公开副本之外的文件或目录，按独立仿真工作目录解析。多个条目用空格分隔。依赖清单按代码引用统计，具体分支可能只读取其中一部分。

若在已有授权仿真环境中接入一个版本，将该版本的入口和 `modules` 所列文件放到同一个独立目录，保留文件名，按 `external_files` 补齐对应资源。每个版本单独加载，以免混用同名模块。入口由仿真调度器调用 `Policy.step`。工作单、视觉观测、关节反馈与指令历史通过接口提供。

**公开范围**

本目录用于源码审阅与结果追溯。单独下载后缺少完整仿真环境和资源。未附第三方源码、机器人模型与网格、相机及设备标定文件、实机配置、运行日志、离线数据包或权重。策略自身的任务参数、抓取姿态和仿真运动学计算保留在源码中。

为移除原先嵌入 Python 的设备参数，以下辅助模块有明确改动。入口文件均保持原样。

- [shared/robot.py](shared/robot.py) 将仿真复位姿态改为从本地 `local_kinematics.py` 读取。空机建模逻辑仍需外部 URDF、网格与关节参数。
- [BR1n2](BR1n2/calibrated.py)、[C1G1n1](C1G1n1/c1_data.py)、[C3G1n1](C3G1n1/c3_data.py)、[C3R1n6](C3R1n6/arm.py) 和 [C4R2n1](C4R2n1/pad_data.py) 的辅助模块将原有运动学数据改为从各自的 `local_kinematics.py` 导入。版本表的 `local_kinematics` 列给出所需符号名。各版本的数据结构不同。
- C3G3n5 的 `chain.py`、C3R1n3 的 `arm_model.py` 和 C3R1n9 的 `chain_data.py` 只保存预生成的模型或标定数据，按外部依赖列出。

所有公开 Python 文件均通过语法编译检查。这里的核验针对文件和记录的一致性，未在缺少上述资源的公开目录中重跑实验。
