# 赛前盲测对比 · 离线验证台

本目录**只依赖 Python 3.11 标准库与内置 sqlite3**，用于在没有 PostgreSQL / Redis /
scikit-learn 的环境里，端到端验证盲测业务规则。生产实现仍在 `backend/domain/blind_*`，
使用 FastAPI + Postgres + sklearn；这里用纯 Python 的 softmax 三分类器复刻同一套
“标准化 + 多项逻辑回归”管线，结论方向由数据可分性决定。

## 运行

    python3 -I verify/run_verify.py

`-I` 以隔离模式运行，不吸收当前目录的第三方同名模块。

## 覆盖的规则

| 编号 | 规则 | 对应实现 |
|---|---|---|
| R1 | 两套模型都不碰留作盲测的**整组**参考板（按 scan_group 整组剔除） | `engine.training_pack` |
| R2 | 盲标签在两套模型对全部盲板**交齐预测前密封**，接口读标签/揭盲/发成绩均被拒 | `Engine.label_guard` / `reveal` / `issue` |
| R3 | 盲测可**断点续跑**；重试命中已交预测即跳过，**绝不覆盖** | `Engine.run_predictions`（逐条独立持久化 + `ON CONFLICT DO NOTHING` 语义） |
| R4 | 班长**改标签和发成绩同一事务**：改标先落定，再用**原预测按新标签重算**，留痕保留旧标签 | `Engine.relabel_and_issue` |
| R5 | 成绩签发冻结预测/标签**快照**，接口可脱离当前表状态**按快照复算**，逐位一致；后续改标不影响历史签发 | `Engine._issue` / `recompute` |

## 两模型如何体现“各判错什么”

- `lamp_only`：仅用 6 个灯段亮灭特征（缺灯、误亮、重复翻转、稳定错位、左右排错误）。
- `full_signal`：现用模型，额外使用稳定时间与电流等 4 个模拟量特征。
- 合成读数注入了灯段翻转毛刺与模拟量抖动。灯段毛刺对两套模型都是干扰，而模拟量痕迹
  只有 `full_signal` 能利用，因此在盲板上两模型呈现不同的错判类别，成绩接口逐类输出
  错判数（`per_class.confused_as`）与混淆矩阵，并列出两模型结论不一致的标本。

## 文件

- `mini_lr.py`：纯标准库 softmax 三分类器（对齐 sklearn 管线结构）。
- `data_gen.py`：特征派生与带噪声合成读数（移植自 `backend/domain/features.py`、`demo_reference.py`）。
- `grading.py`：评分纯函数，与 `backend/domain/blind_grading.py` 同口径。
- `engine.py`：sqlite 版盲测引擎，规则与 `backend/domain/blind_trial.py` 逐条对齐。
- `run_verify.py`：端到端断言脚本，打印两套模型的混淆矩阵与各类错判。
