# LayerMind · 多图空间推理评测基准

<p align="center">
  <a href="https://walnutpz.github.io/layermind/">项目主页</a> &nbsp;·&nbsp;
  <a href="#快速开始">快速开始</a>
</p>

<p align="center">
  <img src="assets/overview.png" width="100%" alt="LayerMind 多图空间推理评测基准。40 道题，229 张图纸，覆盖场地测绘、通视与反射、跨层布线、仓储时空协调和机械装配与检修。">
</p>

**LayerMind** 关注多模态模型如何理解同一系统的多张图纸。当布局、连接关系和运行条件分散在不同图中时，模型能否把这些信息联系起来，推断各部分如何相互影响？

## 例题

**[第 21 题 · PCB 返修](dataset/questions/21/instruction.md)**　怎样调换六个插头，才能用最少的工时接通指定线路？

<p align="center">
  <a href="dataset/questions/21/01.png"><img src="dataset/questions/21/01.png" width="24%" alt="第一层铜线 L1"></a>
  <a href="dataset/questions/21/02.png"><img src="dataset/questions/21/02.png" width="24%" alt="第二层铜线 L2"></a>
  <a href="dataset/questions/21/03.png"><img src="dataset/questions/21/03.png" width="24%" alt="第三层铜线 L3"></a>
  <a href="dataset/questions/21/04.png"><img src="dataset/questions/21/04.png" width="24%" alt="第四层铜线 L4"></a>
</p>

四张图分别画出电路板的四层铜线。沿蓝线追踪线路时，遇到橙环，就要在另一层的相同坐标接着找。背面图左右翻转，需要先按刻度对齐。

模型要给出最终接法（`answer`），并列出每次交换的槽位和总工时（`evidence`）。[评分器](evaluation/graders/pcb/)会逐步执行交换，检查接法并重新计算工时。只要达到最优，交换顺序可以和[参考解](dataset/references/21/gold.json)不同。

## 题库

LayerMind 包含 10 种题型，每种有 1 道简单题、1 道中等题和 2 道困难题。点击题型可查看对应的第一道题。

| 任务 | 题型与题号 | 示例问题 |
| --- | --- | --- |
| 场地测绘 | [挖方复核](dataset/questions/01/instruction.md) 01‑04<br>[漫流进水](dataset/questions/05/instruction.md) 05‑08 | 各区运出多少土？<br>哪里最先积水？ |
| 通视与反射 | [座席通视](dataset/questions/09/instruction.md) 09‑12<br>[镜面巡检](dataset/questions/13/instruction.md) 13‑16 | 哪些座位合格？<br>镜中能看到哪些灯？ |
| 跨层布线 | [光纤追踪](dataset/questions/17/instruction.md) 17‑20<br>[PCB 返修](dataset/questions/21/instruction.md) 21‑24 | 信号传到哪里？<br>怎样接线最省时？ |
| 仓储时空协调 | [车辆错峰](dataset/questions/25/instruction.md) 25‑28<br>[冷链接驳](dataset/questions/29/instruction.md) 29‑32 | 发车要错开多久？<br>怎样换乘最快？ |
| 机械装配与检修 | [卡口旋入](dataset/questions/33/instruction.md) 33‑36<br>[探头检修](dataset/questions/37/instruction.md) 37‑40 | 从哪一档旋入？<br>探头该怎样移动？ |

## 数据格式

[题库索引](dataset/index.json)中的 `tasks` 列出题型名称，`items` 按题号排列。以下是第 21 题的记录。

| 字段 | 含义 | 第 21 题 |
| --- | --- | --- |
| `id` | 两位题号 | `21` |
| `group` | 任务类别 | 跨层布线 |
| `task` | 题型标识 | `pcb` |
| `difficulty` | 难度 | `Easy` |
| `instruction` | 中文题面路径 | [instruction.md](dataset/questions/21/instruction.md) |
| `images` | 按输入顺序排列的图片路径 | [4 张原图](dataset/questions/21/) |

路径均相对于 `dataset/`。只给模型发送 [questions/](dataset/questions/) 中当题的题面和原图。评分器读取 [references/](dataset/references/) 中的场景数据 `scene.json` 和参考解 `gold.json`。

每份答卷是一个 JSON 对象，只包含 `answer` 和 `evidence` 两个对象。具体字段见各题的「输出格式」。[第 21 题示例答卷](examples/prediction.json)取自参考解。

## 快速开始

在仓库根目录使用 Python 3.12。读题只需标准库。安装评分依赖后，可直接用示例答卷试跑，无需模型接口。

```bash
python -m evaluation show 21
python -m pip install -r requirements.txt
python -m examples.evaluate
```

[离线示例](examples/evaluate.py)先给第 21 题的参考解评分，再把总工时从 31 改成 32。两次接法和交换顺序完全相同。第一份答卷得 1 分，第二份因工时与实际操作不符，得 0.875 分，未完整通过。

### 评测自己的模型

[推理示例](examples/predict.py)兼容支持多图输入的 Chat Completions 接口。将环境变量 `ENDPOINT` 设为完整接口地址，`MODEL` 设为模型名称。需要密钥时设置 `LAYERMIND_API_KEY`。

```bash
python -m examples.predict 21 --endpoint "$ENDPOINT" --model "$MODEL"
python -m evaluation score 21 predictions/21.json
python -m evaluation batch predictions/
```

第一条命令发送第 21 题，将回复原样写入 `predictions/21.json`。不同模型的答卷请分目录保存，可用 `--output-dir` 指定目录。已有答卷时，直接运行后两条命令即可。

运行 `python -m unittest discover -s tests` 可离线检查全部 40 道题、参考解和评分器。

## 评测规则

**标准评测（Direct）** 每题新开一个会话，先发送中文题面，再按编号发送全部原始 PNG。模型单轮作答，不使用工具，每题只计一次成绩。

若接口报告生成截断（`finish_reason=length`），重新运行同一命令，用原配置补测一次。只计补测答卷。两次均截断时，该题计 0 分，未通过。

[评分器](evaluation/scoring.py)按题目规则检查答案和证据。对需要执行的方案，评分器会重放操作，核验合法性、成本和最优性。符合题目要求的等价解均可通过。

- **完整通过率**（`pass_rate`）为完整通过的题数除以 40。答案、证据和题目要求的各项检查全部通过时，`passed` 为 `true`。
- **平均部分分**（`mean_score`）为 40 道题得分（`score`）的平均值。每题满分为 1，答案和证据各占一半，分项得分见 `parts`。

无法解析的答卷计 0 分。超时、断流等接口故障按缺测处理。批量评分在 `missing` 中列出缺题，收齐 40 题前，全卷指标为 `null`。

## 许可与署名

LayerMind 的题目、图纸、参考解、代码和文档采用 [CC BY 4.0](LICENSE)。使用时请注明 **LayerMind · WalnuTpz**，附上[许可链接](https://creativecommons.org/licenses/by/4.0/)并注明所作修改。字体来源见[素材说明](assets/NOTICE.md)。
