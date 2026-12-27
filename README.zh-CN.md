# 环下润滑角接触球轴承热反馈

**作者**　麻若琇 · [软件引用信息](CITATION.cff)

[English](README.md) · [求解器说明](solver/README.zh-CN.md) · [结果字段](solver/OUTPUT.md) · [后处理与绘图](analysis/README.md)

程序用于比较不同供油质量流量和轴向载荷下的外圈温升。Python 求解分层热弹流润滑与热网络，C# 积分钢球和保持架运动。公开包只附合成工况和合成演示数据，不含论文原始测量值、历史热初值或计算结果。

## 先运行后处理示例

在 Python 3.11 或更新版本的独立环境中，从仓库根目录依次运行。每次输出使用新目录。

```sh
python -m pip install -r requirements.txt
python -m analysis.demo example-data
python -m analysis.feedback example-data example-output
python -m analysis.figures example-data example-figures --zh
python -m unittest discover -s analysis -t . -v
```

示例独立生成 7 个工况的 20 条合成记录，计算 6 组配对差分，输出 3 幅组图，每幅含 PDF、SVG 和 600 dpi PNG。中文绘图需要本机安装中文字体。示例中 observed 一列也是合成值。替换为自己的数据时，先阅读[输入与单位](analysis/README.md)。

## 再运行求解器

```sh
cd solver
python -X utf8 -m bearing_solver switches
python -X utf8 -m bearing_solver films
python -X utf8 -m bearing_solver demo
python -X utf8 -m unittest discover -s tests -v
```

动力学演示和长算需另装 PowerShell 7.4 或更新版本，并能从终端调用 pwsh。短算只做一轮，用于检查动力学、润滑和传热程序的衔接。整机平衡、回放和每沟 5 个留出状态的抽验由 run 命令执行。长算耗时及存储需求见[求解器说明](solver/README.zh-CN.md)。

## 如何比较

| 配置 | 接触区入口与壁温 | 腔体、兜孔与引导带物性 |
|---|---|---|
| M101 | 按供油温度取值 | 按供油温度取值 |
| Vc_only | 随温度更新 | 按供油温度取值 |
| Vf_only | 按供油温度取值 | 随温度更新 |
| M111 | 随温度更新 | 随温度更新 |

四种配置都保留热膨胀、热导反馈和膜内能量方程。每个配置须独立求平衡。先计算同一工况变化下的温升增量，再比较不同配置的增量。油携热输运分解和两区交互分解分别重建同一差值，两者不可叠加。

程序采用特定的试件、供油分配与油品参数。更换工况前须复查物性适用范围。算术闭合、网格收敛和试验吻合程度需分开检验。公开版可冷启动，也可读取自行生成的同工况热初值。历史研究的初值、离散修正及实际统计窗会影响结果。

相关文献见[英文首页](README.md#background)。采用 [MIT 许可](LICENSE)。使用计算结果时建议同时记录代码版本、工况、网格、时间步长、统计窗和验收结果。
