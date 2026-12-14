# CS482 数据科学期末小组项目（第 16 组）

> **项目题目（中文）**：*“旺丁”背后的消费分化：澳门入境旅客结构与本地饮食零售电子支付微结构的实证研究*  
> **Project Title (EN)**：*Divergent Consumption Behind Rising Arrivals: An Empirical Analysis of Visitor Structure and Sub-Sector E-Payment Dynamics in Macao*

本项目为 **CS482 数据科学（2026 秋季）** 第 16 组期末小组合作仓库，完整覆盖课程要求的 **8 步 Data Science Lifecycle**，所有数据均来源于**澳门特别行政区政府统计暨普查局（DSEC）**公开官方数据库（更新至 2026 年 10 月 / 2026 年第 3 季）。

**最终英文提交版** · [下载 PDF](report/final_en/CS482_Group16_MacaoConsumptionDivergence_EN.pdf) · [Overleaf 源码包](CS482_Group16_Overleaf_EN.zip)

📌 **详细选题论证、8 步技术架构、五人分工与排期请阅读：[PROPOSAL.md](./PROPOSAL.md)**

---

## 1. 团队成员（Group 16）

| 组别 | 学号 / 学生证 | 姓名 | 角色 | 负责模块与目录 |
| :---: | :---: | :---: | :---: | :--- |
| 16 | `1230036107` | **陈功** | **组长** | 模块 1：统筹 + 数据工程 + 问题定义（`src/01_data_prep/`） |
| 16 | `1230025072` | **易震名** | 组员 | 模块 2：探索性数据分析（EDA）与核心可视化（`src/02_eda/`） |
| 16 | `1230012989` | **成雅铮** | 组员 | 模块 3：无监督学习（时间序列聚类与业态画像）（`src/03_clustering/`） |
| 16 | `1230036049` | **杨力宁** | 组员 | 模块 4：统计建模与驱动归因（多元/Ridge 回归）（`src/04_regression/`） |
| 16 | `1230025156` | **刘釜征** | 组员 | 模块 5：模型评估 + 落地闭环 + 合规排版（`src/05_evaluation/`） |

---

## 2. 仓库目录结构

```text
.
├── README.md                       # 仓库总览与 GitHub 协作指南（本文件）
├── PROPOSAL.md                     # 项目统筹方案、研究框架、8步流程与五人详细分工
├── requirements.txt                # Python 依赖环境清单
├── .gitignore                      # Git 忽略规则（排除缓存与 Office 临时文件）
├── 老师的话.docx                   # 课程项目指导书与评分标准原件
│
├── data/                           # 官方数据目录（原始数据只读，严禁直接修改！）
│   ├── 01_macro_monthly/           # 10 个月度宏观/旅游/出入境 CSV（至 2026.10）
│   ├── 02_e_payment_raw/           # 22 个月度细分业态电子支付 Excel（2025.01–2026.10）
│   ├── 03_macro_quarterly/         # 6 个季度宏观对照 CSV（至 2026 Q3）
│   └── 04_processed/               # 【模块 1 产出】清洗、链式还原并对齐后的标准总表 CSV
│
├── src/                            # 按模块解耦的分析代码（每人只改自己目录，零冲突）
│   ├── 01_data_prep/               # 模块 1（陈功）：Excel 批量解析、指数还原、多表合并
│   ├── 02_eda/                     # 模块 2（易震名）：探索性数据分析、剪刀差与相关性可视化
│   ├── 03_clustering/              # 模块 3（成雅铮）：15 业态时间序列聚类与阵营画像
│   ├── 04_regression/              # 模块 4（杨力宁）：多元/Ridge 回归弹性归因与季度交叉印证
│   └── 05_evaluation/              # 模块 5（刘釜征）：VIF、残差/DW、TimeSeriesSplit 交叉验证
│
├── outputs/                        # 分析产出物（统一输出，供报告直接引用）
│   ├── figures/                    # 高清图表（建议 300 DPI PNG / SVG，统一命名 fig1_xxx.png）
│   └── tables/                     # 汇总统计与模型结果表（CSV / Markdown）
│
└── report/                         # 期末报告文档
    ├── drafts/                     # 各成员分章节初稿（如 sec1_xxx.md / .docx）
    ├── final/                      # 中文报告
    └── final_en/                   # 英文提交版 PDF 和 LaTeX 源码
```

---

## 3. 环境配置（Quick Start）

建议使用 Python 3.10+ 运行本项目代码：

```bash
# 1. 克隆仓库
git clone https://github.com/Leo0902110/CS482-Group16-Macao-Consumption-Divergence.git
cd CS482-Group16-Macao-Consumption-Divergence

# 2. 创建并激活虚拟环境（可选但推荐）
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 3. 安装依赖
pip install -r requirements.txt
```

---

## 4. GitHub 小组协作规范（防冲突必读）

为了在 10 天冲刺期内高效并行、避免代码与文档覆盖，请全员遵守以下规则：

1. **原始数据只读原则**：`data/01_macro_monthly/`、`data/02_e_payment_raw/`、`data/03_macro_quarterly/` 为官方原件，**任何人不得直接编辑**；所有代码统一读取 `data/04_processed/` 中的清洗总表。
2. **目录隔离原则**：每位成员只在自己负责的 `src/0X_xxx/` 目录和 `report/drafts/` 对应章节文件中开发。
3. **分支与提交规范**：
   * 每次开发前先拉取最新主分支：`git checkout main && git pull origin main`
   * 在个人分支开发（命名：`feat/m2-eda`、`feat/m3-clustering`、`feat/m4-regression`、`feat/m5-eval`），完成后提交 **Pull Request (PR)** 由组长检查合并。
   * Commit 信息写清模块与改动，例如：`[M2] add sub-sector divergence heatmap`、`[M4] fit log-linear ridge regression`。
4. **图表与文件命名**：
   * 图片存入 `outputs/figures/`，命名格式：`fig{编号}_{英文简名}.png`（如 `fig1_subsector_divergence.png`），统一设置 `dpi=300`、字体清晰（中文图表注意配置 `SimHei` / `Microsoft YaHei` 避免乱码）。
   * 表格存入 `outputs/tables/`，命名格式：`tab{编号}_{英文简名}.csv`。

---

## 5. 关键时间节点与提交红线

* **内部定稿与提前提交日**：**2026 年 12 月 13 日（周日）**
* **官方最终截止日**：**2026 年 12 月 15 日（周二）23:59（UTC+8）**（⚠️ 当晚 19:00–21:00 有 **测验 2**，务必提前提交！）
* **提交要求（Moodle）**：
  * 仅提交 **1 个 PDF 文件**：[最终英文报告](report/final_en/CS482_Group16_MacaoConsumptionDivergence_EN.pdf)（无需提交代码压缩包，但正文须完整交代数据来源、清洗逻辑、模型方法与评估指标以供核查）。
  * **正文严格控制在 3–5 页 A4**：单栏、11 号字体、1.5 倍行距；**正文图表计入页数**。
  * **不计入页数限制**：封面页（含全员姓名与学号）、参考文献、个人职责与贡献声明、AI 使用声明。
  * **学术诚信**：所有代码、数据与结论必须由本人运行核验，AI 辅助使用情况须如实写入 AI 使用声明。
