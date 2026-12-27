# 环下润滑角接触球轴承求解器

**作者**　麻若琇

程序按单套轴承输入载荷与供油量。C# 负责钢球和保持架时程积分，Python 负责分层热弹流润滑、旋流与两套支承各 17 个温度节点的联立求解。示例工况为合成输入，不含试验温度表、研究计算结果或预先求得的油膜场。

## 运行

在项目根目录启用 Python 3.11 或以上版本的独立环境，随后执行以下命令。

```sh
cd solver
python -m pip install -r requirements.txt
python -X utf8 -m bearing_solver switches
python -X utf8 -m bearing_solver films
python -X utf8 -m bearing_solver demo
python -X utf8 -m unittest discover -s tests -v
```

前两种求解器命令只依赖 NumPy 与 SciPy。动力学演示、整机长算及集成测试另需 PowerShell 7.4 或更高版本，终端须能执行 `pwsh`。积分器通过本地脚本编译随附的 C# 源码，临时输入和二进制时程存放在独立临时目录。测试环境缺少 `pwsh` 时会明确跳过集成测试。命令行在标准输出中仅写 UTF-8 JSON，进度和低温搜索记录写到标准错误。二进制时程要求小端主机。本版已在 Windows 与 PowerShell 7.6.9 上实测。Linux 与 macOS 需要可用的 PowerShell、Add-Type 编译权限与临时目录写权限，尚未跨系统实测。

| 命令 | 计算边界 |
| --- | --- |
| `switches` | 人为给各节点不同温度，检查四种配置下的接触入口、两壁、腔油和引导油有效温度。 |
| `films` | 从赫兹压力初始化两沟油膜，先求等温解，再启用分层能量方程。加 `--fine` 使用 28 × 14 面内分辨率。 |
| `demo` | 使用 8 × 4 面内分辨率及半膜四层，计算局部响应表、自由动力学和双支承热网。只做一轮。 |
| `run` | 采用 28 × 14 面内分辨率及半膜四层，求解整机反馈并进行端点回放与双沟抽验。 |

合成示例短算共 270 ms，积分步长 2 µs，记录间隔 20 µs，共 13,500 个记录区间。统计末 12 个保持架整转。演示会输出 `outer_convergence_tested=false`，单轮热平衡只说明离散收支的一致性。

## 工况与初值

复制 [example.json](bearing_solver/example.json) 后填写五个字段。每次启动独立进程，只允许一个工况。单套供油质量流量单位为 kg/s，轴向载荷单位为 N，入口温度单位为 ℃。速度指数由内径毫米数与轴转速的每分钟转数相乘得到。工况名只用作标识。默认 20 颗钢球、纯轴向载荷，试件几何与油品参数见 [specimen.json](bearing_solver/specimen.json)，支承及经验参数见 [assumptions.json](bearing_solver/assumptions.json)。改变油品、几何或球数之前，须检查动力学与换热程序中所用常数。

```sh
python -X utf8 -m bearing_solver films --case bearing_solver/example.json --fine
python -X utf8 -m bearing_solver run --case bearing_solver/example.json --model M111 --out runs/base
```

每个长算必须指定新的输出目录。单项可能耗时数小时，原始时程和统计数组可达数百兆字节。默认冷启动将所有网络节点置于供油温度，初始引导力矩取零，离散修正系数取 1。自动加密在获得首轮时程后才有可用的轨迹信息。

已在本机得到通过验收的同工况 M111 后，可选择以下热启动方式。

```sh
python -X utf8 -m bearing_solver run --case bearing_solver/example.json --model M101 --warm runs/base --out runs/frozen
```

热启动读取可信的本地 `portable.json`、`main.json`、`main_field.npz` 和 `main_trajectory.npz`，检查同工况、反馈边界、物性、网格及时间数据，并重建稳态场与切向表。开源版未附带论文的历史热初值和离散修正系数。初值和统计窗变化可能影响迭代路径，不能据此保证论文端点逐位复现。

## 反馈配置与验收

四种配置都保留热膨胀和热网反馈。M101 关闭接触区和腔体引导区两组反馈，M111 同时开启。`Vc_only` 单独开启接触区，`Vf_only` 单独开启腔体引导区。关闭接触区反馈时，入口和两壁都采用供油温度，膜内分层能量方程、局部压黏关系和剪切发热仍然保留。关闭腔体引导区反馈时，相应摩擦物性取供油温度，热网继续按实际节点温度计算传热和油焓。比较四态时需要考虑整机重新平衡的影响。

长算的速度指数达到 220 万 mm·rpm 时使用 1 µs 积分步长，其余工况为 2 µs。初窗 96 个保持架整转，按迭代状态最多加倍一次。在 24 轮内要求连续四轮通过并完成直接回代。判据分别见 [kernel.py](bearing_solver/kernel.py)、[iteration.py](bearing_solver/iteration.py) 和 [stability.py](bearing_solver/stability.py)。

当路径已经二分至 1/128 且 13 个牛顿试探向量均被低温保护拒绝，或初始向量已低于原温差保护线时，程序转入备用搜索。对于比入口温度低 80 K 以上的试探值，要求绝对温度不低于 200 K，单次更新降温不超过 80 K。这个数值保护范围不代表滑油物性有实测数据支持。最终解必须由原牛顿方法直接接受。质量、载荷及能量残差分别小于 7×10⁻⁹、10⁻¹⁰、10⁻⁹ W，最小膜厚大于 0.005 µm，最低充满度大于 −10⁻⁹。

完整本地判据见 `portable.json` 的 `passed`。主档 `main.json` 的同名字段只反映整机外迭代是否收敛。完整检查还包括末窗时程回放、正式统计段 RK4 子步单坐标零越界、内外沟各五个不同留出点的直接解核查。程序正常完成但验收未通过时退出码为 2。异常退出保留已有文件，并尽可能写出 `failed.json`。不可将缺失工况当作数值零参与差分。

[输出字段与测试记录](OUTPUT.md) 提供单位、提取方法和复核范围。正式研究仍需按具体工况检查网格、统计窗、物性外推程度和试验误差。
