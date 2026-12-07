<!--
附件页（不计入 3–5 页正文页数限制）
内容：封面页 / 个人职责与贡献声明 / AI 使用与验证声明 / 参考文献
依据：《老师的话》——封面页、参考文献、单独的贡献声明和 AI 使用声明不计入页数限制；
      封面页必须包含全部成员姓名与学生证号；必须单独列出每位成员的具体职责与贡献。
排版提示：本文件为附件源稿，统稿时按「封面→正文 Section 1–5→本附件」顺序拼接为单个 PDF。
-->

# 附件（附录，不计入正文 3–5 页限制）

---

## 封面页（Cover Page）

# “旺丁”背后的消费分化：澳门入境旅客结构与本地饮食零售电子支付微结构的实证研究

### Divergent Consumption Behind Rising Arrivals: An Empirical Analysis of Visitor Structure and Sub-Sector E-Payment Dynamics in Macao

**课程 Course**：CS482 数据科学　Data Science　（2026 秋季学期）　  **小组 Group**：第 16 组（Group 16）

**成员与学号（Group Members & Student IDs）**

| 姓名 Name | 学号 / 学生证 Student ID | 角色 Role |
| :---: | :---: | :---: |
| 陈功 Chen Gong | 1230036107 | 组长（团队负责人） |
| 易震名 Yi Zhenming | 108380 | 组员 |
| 成雅铮 Cheng Yazheng | 1230012989 | 组员 |
| 杨力宁 Yang Lining | 109766 | 组员 |
| 刘釜征 Liu Fuzheng | 1230025156 | 组员 |

**数据来源 Data Source**：澳门特别行政区政府统计暨普查局（DSEC）公开统计数据（截至 2026 年 10 月 / 2026 年第 3 季）

**提交日期 Submission Date**：2026 年 12 月 15 日　  **文件 File**：`CS482_Group16_MacaoConsumptionDivergence.pdf`

---

## 个人职责与贡献声明（Individual Contribution Statement）

本项目五名成员均承担「独立代码 + 独立正文章节」的可核验工作，团队按模块解耦、目录隔离协作（详见仓库 `README.md` 与 `PROPOSAL.md`）。各成员具体职责与可核验交付物如下：

| 成员 | 学号 | 负责模块与目录 | 具体职责与贡献 | 可核验交付物 |
| :---: | :---: | :--- | :--- | :--- |
| **陈功** | 1230036107 | 模块 1：统筹 + 数据工程 + 问题定义<br>`src/01_data_prep/` | 统筹进度、审核 Pull Request 与最终统稿提交；界定 RQ1–RQ3 与研究动机；编写 ETL 脚本批量解析 22 份电子支付 Excel、以 2025-01=100 链式重构 15 业态月度指数并对齐宏观表；撰写 Section 1–2 | `data/04_processed/*.csv`、清洗脚本、Section 1–2 初稿、终版 PDF 上传 |
| **易震名** | 108380 | 模块 2：探索性数据分析与可视化<br>`src/02_eda/` | 输出 15 业态与宏观指标描述性统计；分析季节性、节假日效应与「旅客增长 vs 业态分化」剪刀差；绘制 2 张高信息密度核心图；撰写 Section 3.1 | EDA 代码、2 张 300 DPI 图、描述统计表、Section 3.1 初稿 |
| **成雅铮** | 1230012989 | 模块 3：无监督学习（时间序列聚类）<br>`src/03_clustering/` | 对 15 业态标准化序列做时间序列聚类（层次聚类/K-Means，比较欧氏与相关性/DTW 距离）；以轮廓系数与树状图定簇数 $K$；提炼阵营业务画像；撰写 Section 3.2 | 聚类代码、聚类结果表 `tab1–tab3`、树状图/画像图、Section 3.2 初稿 |
| **杨力宁** | 109766 | 模块 4：统计建模与驱动归因<br>`src/04_regression/` | 对各阵营代表业态构建对数 OLS 与 Ridge 回归；引入不过夜占比、酒店住客、跨境车流、CPI 与季节哑变量量化边际弹性与显著性；结合季度数据宏观交叉印证；撰写 Section 3.3 | 回归建模代码、系数/弹性表 `tab4–tab7`、系数森林图、Section 3.3 初稿 |
| **刘釜征** | 1230025156 | 模块 5：模型评估 + 落地闭环 + 合规排版<br>`src/05_evaluation/` | 独立复算并评估回归与聚类模型（VIF、残差正态性/Jarque-Bera、Durbin-Watson、Breusch-Pagan、TimeSeriesSplit 滚动 CV 的 RMSE/MAE/MAPE，OLS vs Ridge）；撰写 Section 4–5；整理封面、参考文献、贡献声明与 AI 声明，统筹 3–5 页单栏排版 | 评估脚本 `run_evaluation.py`、指标表 `tab8a–c`、评估图 `fig6`、Section 4–5 初稿、合规排版 PDF 终稿 |

*说明：上述每位成员均能独立解释其负责的方法、代码与结论；对应源码与产出物均可于仓库 `src/0X_*/`、`outputs/`、`report/drafts/` 中核验并复现。*

---

## AI 使用与验证声明（AI Usage & Verification Statement）

本小组在使用人工智能（AI）工具时严格遵守课程学术诚信规定，具体说明如下：

**一、使用的 AI 工具与用途**
1. **代码辅助与调试**：使用 AI 编程助手协助撰写、调试与优化 Python 分析脚本（数据清洗、聚类、回归、模型评估与绘图），以及排查运行报错。
2. **概念理解与方法选择**：使用 AI 辅助理解层次聚类、岭回归、Newey-West 稳健标准误、TimeSeriesSplit 交叉验证与 VIF/残差诊断等方法原理，帮助选择恰当方法与参数。
3. **语言润色**：使用 AI 对报告文字与图表标题进行中英文表达润色。

**二、独立验证方式（关键）**
1. **代码运行验证**：所有分析脚本均由本人在本地 Python 环境（Python 3.13 + `requirements.txt` 依赖）独立运行，结果可一键复现。
2. **结果交叉核对**：模型评估模块（模块 5）**不直接引用上游结论，而是从清洗总表独立重建模型并逐项对拍**，例如 OLS/Ridge 的 TimeSeriesSplit CV RMSE 与 Durbin-Watson 统计量在全部代表序列上与模块 4 结果**完全一致（差值 = 0）**，VIF、轮廓系数等指标亦逐位吻合，证实无 AI 幻觉或捏造数值。
3. **数据与文献核实**：所有数据均来自 DSEC 官方公开数据库原件，全部参考文献均为真实可查来源，未使用任何未经核实的 AI 生成数据或文献。
4. **人工判读**：报告的结论、口径与不确定性讨论均由本人结合领域知识独立撰写与判断。

*每位成员均对本组提交内容的准确性、完整性与原创性负责，并能够解释其负责部分的方法、代码与结论。*

---

## 参考文献（References）

**数据来源（官方统计）**

[1] 澳门特别行政区政府统计暨普查局（DSEC）. 饮食业及零售业电子支付交易统计（2025 年 1 月–2026 年 10 月）. 澳门：DSEC. https://www.dsec.gov.mo/　（数据集：22 份月度细分业态电子支付 Excel，`data/02_e_payment_raw/`）

[2] DSEC. 入境旅客、不过夜旅客及参团旅客月度统计（至 2026 年 10 月）. https://www.dsec.gov.mo/　（`data/01_macro_monthly/`）

[3] DSEC. 酒店业场所统计（入住率、住客数、平均留宿时间）月度统计（至 2026 年 10 月）. https://www.dsec.gov.mo/

[4] DSEC. 跨境汽车流量月度统计（至 2026 年 10 月）. https://www.dsec.gov.mo/

[5] DSEC. 综合消费物价指数（CPI）月度统计. https://www.dsec.gov.mo/

[6] DSEC. 零售业销售额及旅客人均消费季度统计（至 2026 年第 3 季）. https://www.dsec.gov.mo/　（`data/03_macro_quarterly/`）

**方法参考文献（Methodological References）**

[7] Ward, J. H. (1963). Hierarchical grouping to optimize an objective function. *Journal of the American Statistical Association*, 58(301), 236–244.

[8] MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations. *Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability*, 1, 281–297.

[9] Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53–65.

[10] Davies, D. L., & Bouldin, D. W. (1979). A cluster separation measure. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, PAMI-1(2), 224–227.

[11] Caliński, T., & Harabasz, J. (1974). A dendrite method for cluster analysis. *Communications in Statistics*, 3(1), 1–27.

[12] Hubert, L., & Arabie, P. (1985). Comparing partitions. *Journal of Classification*, 2(1), 193–218.

[13] Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics*, 12(1), 55–67.

[14] Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.

[15] Durbin, J., & Watson, G. S. (1951). Testing for serial correlation in least squares regression. II. *Biometrika*, 38(1/2), 159–178.

[16] Shapiro, S. S., & Wilk, M. B. (1965). An analysis of variance test for normality (complete samples). *Biometrika*, 52(3/4), 591–611.

[17] Jarque, C. M., & Bera, A. K. (1980). Efficient tests for normality, homoscedasticity and serial independence of regression residuals. *Economics Letters*, 6(3), 255–259.

[18] Breusch, T. S., & Pagan, A. R. (1979). A simple test for heteroscedasticity and random coefficient variation. *Econometrica*, 47(5), 1287–1294.

**软件工具（Software）**

[19] Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

[20] Seabold, S., & Perktold, J. (2010). statsmodels: Econometric and statistical modeling with Python. *Proceedings of the 9th Python in Science Conference*.

[21] Harris, C. R., et al. (2020). Array programming with NumPy. *Nature*, 585, 357–362.
