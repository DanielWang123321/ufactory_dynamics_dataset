# `ufactory_dynamics` 项目任务清单（Todolist）

> 当前状态：**已完成全部 5/5 款机械臂（`xarm6`、`lite6`、`xarm5`、`uf850`、`xarm7`）共 `50/50` 组真机裸法兰动力学数据集采集、Gate-4 QA 质检入库与全局索引冻结（[datasets/INDEX.json](datasets/INDEX.json)，`619,784` 帧，`273 MB`）**。

---

## 阶段一：仓库基建、单机标定与采集架构开发（已完成）

- [x] 初始化本地 Git 与 GitHub 私有仓库 `DanielWang123321/ufactory_dynamics`，配置 `.gitignore` 隔离未质检暂存目录 `runs_staging/`
- [x] 调研只读参考仓 `ufactory_mujoco` 与 `ufactory_genesis` 被动动力学参数差异，完成开发-测试总文档 [`docs/dev_test_plan.md`](docs/dev_test_plan.md)
- [x] 复制五机最小无视觉碰撞模型资产至 `assets/{xarm5,xarm6,xarm7,lite6,uf850}/`（与上游仓 FK 零偏差）
- [x] 同步并固化五机 Schema v1 单机运动学标定 YAML 至 `calibrations/`，包括基于 POE 旋量自包含重建导出的 `xarm5_kinematics_D43A02.yaml`
- [x] 完成五机在线只读运动学标定核验（`calib-sync --robot all --verify-only` 5/5 PASS，SN / SHA-256 绑定与控制器 FK 校验通过）
- [x] 实现核心软件包 `ufactory_dynamics/`（`config`、`schema`、`rt30000`、`calibration`、`trajectories`、`safety`、`cleaning`、`qa`、`session`、`cli`）及 7 个 CLI 工具
- [x] 完成五机全工况离线轨迹安全预检（`traj-preflight --robot all --regime all` 50/50 PASS）与全部离线单元测试（`pytest` 17/17 PASS、`ruff` 零告警）

## 阶段二：TCP `30000` 实时流核验、固件口径摸底与单机冒烟（已完成）

- [x] 五机 TCP `30000` 被动只读高频抓包核验（`rt-probe --robot all --read-only` 5/5 PASS：固定 `804 B` 帧，中位频率 `248.1–249.4 Hz`，`non_monotonic_count=0`）
- [x] `xarm6` 固件口径摸底实验（`rt-probe --robot xarm6 --probe-motion --confirm-real` PASS），固化 [`configs/firmware_semantics.json`](configs/firmware_semantics.json)：实测 `actual_qd` 滞后 `28.203 ms`、`actual_qdd` 滞后 `36.261 ms`，`Mode 1` 需记录上位机解析轨迹 `cmd_q/qd/qdd`
- [x] `xarm6` 静态 `S1`（3 姿态子集：`0,1,9`）真机闭环冒烟测试（Gate 0 → Gate 1 → Gate 2 `sdk-sim` → Gate 3 → 实机采样 `2227` 帧/`248.45 Hz` → 平稳回零 `home_err=0.0 rad`，与历史 S1 基线偏差 `<= 2e-6 Nm`）
- [x] 基于真机实测控制器周期调度特征（约 `1.2%` 帧间隔 `~5.8–5.9 ms`，单帧丢包约 `~8.0 ms`）离线校准 Gate 4 单步抖动阈值为 `6500 us`（`>= 99%`），并增加 `S1` 完整 20 姿态门禁（`--allow-subset` 禁止与 `--promote` 组合）

## 阶段三：五机真机全工况正式采集（已完成）

> 全机统一采集前置门禁：对目标机型执行只读核验
> `conda run -n py313 calib-sync --robot <robot> --verify-only && conda run -n py313 rt-probe --robot <robot> --read-only --duration 0.5`
> （`D1` / `D2` 必须严格按 `low -> med -> high` 逐级解锁采集）

### `xarm6`（SN: `XI130504F56A14`，IP: `192.168.1.65`，10/10 已入库）
- [x] `S1`（标准 20 姿态回归）：`conda run -n py313 collect-static --robot xarm6 --regime s1 --confirm-real`
- [x] `S2`（30 姿态空间覆盖）：`conda run -n py313 collect-static --robot xarm6 --regime s2 --confirm-real`
- [x] `Q1`（单轴 `2/5/10 °/s` 正反向准静态扫掠）：`conda run -n py313 collect-sweep --robot xarm6 --regime q1 --confirm-real`
- [x] `Q2`（多轴耦合准静态扫掠）：`conda run -n py313 collect-sweep --robot xarm6 --regime q2 --confirm-real`
- [x] `D1`（五次多项式点到点动态激励）：按顺序执行 `--tier low` → `med` → `high`（`conda run -n py313 collect-dynamic --robot xarm6 --regime d1 --tier <tier> --confirm-real`）
- [x] `D2`（5 阶傅里叶 `Mode 1` 周期激励）：按顺序执行 `--tier low` → `med` → `high`（`conda run -n py313 collect-dynamic --robot xarm6 --regime d2 --tier <tier> --confirm-real`）

### `lite6`（SN: `LI100609241B56`，IP: `192.168.1.72`，10/10 已入库）
- [x] `S1`（标准 20 姿态回归）：`conda run -n py313 collect-static --robot lite6 --regime s1 --confirm-real`
- [x] `S2`（30 姿态空间覆盖）：`conda run -n py313 collect-static --robot lite6 --regime s2 --confirm-real`
- [x] `Q1`（单轴 `2/5/10 °/s` 正反向准静态扫掠）：`conda run -n py313 collect-sweep --robot lite6 --regime q1 --confirm-real`
- [x] `Q2`（多轴耦合准静态扫掠）：`conda run -n py313 collect-sweep --robot lite6 --regime q2 --confirm-real`
- [x] `D1`（五次多项式点到点动态激励）：按顺序执行 `--tier low` → `med` → `high`（`conda run -n py313 collect-dynamic --robot lite6 --regime d1 --tier <tier> --confirm-real`）
- [x] `D2`（5 阶傅里叶 `Mode 1` 周期激励）：按顺序执行 `--tier low` → `med` → `high`（`conda run -n py313 collect-dynamic --robot lite6 --regime d2 --tier <tier> --confirm-real`）

### `uf850`（SN: `FX851005F54B07`，IP: `192.168.1.55`，10/10 已入库）
- [x] `S1`（标准 20 姿态回归）：`conda run -n py313 collect-static --robot uf850 --regime s1 --confirm-real`
- [x] `S2`（30 姿态空间覆盖）：`conda run -n py313 collect-static --robot uf850 --regime s2 --confirm-real`
- [x] `Q1`（单轴 `2/5/10 °/s` 正反向准静态扫掠）：`conda run -n py313 collect-sweep --robot uf850 --regime q1 --confirm-real`
- [x] `Q2`（多轴耦合准静态扫掠）：`conda run -n py313 collect-sweep --robot uf850 --regime q2 --confirm-real`
- [x] `D1`（五次多项式点到点动态激励）：按顺序执行 `--tier low` → `med` → `high`（`conda run -n py313 collect-dynamic --robot uf850 --regime d1 --tier <tier> --confirm-real`）
- [x] `D2`（5 阶傅里叶 `Mode 1` 周期激励）：按顺序执行 `--tier low` → `med` → `high`（`conda run -n py313 collect-dynamic --robot uf850 --regime d2 --tier <tier> --confirm-real`）

### `xarm7`（SN: `XS130502F56A0C`，IP: `192.168.1.54`，10/10 已入库）
- [x] `S1`（标准 20 姿态回归）：`conda run -n py313 collect-static --robot xarm7 --regime s1 --confirm-real`（`static_s1_20poses_20261118_041317` 已通过 QA 入库）
- [x] `S2`（30 姿态空间覆盖）：`conda run -n py313 collect-static --robot xarm7 --regime s2 --confirm-real`
- [x] `Q1`（单轴 `2/5/10 °/s` 正反向准静态扫掠）：`conda run -n py313 collect-sweep --robot xarm7 --regime q1 --confirm-real`
- [x] `Q2`（多轴耦合准静态扫掠）：`conda run -n py313 collect-sweep --robot xarm7 --regime q2 --confirm-real`
- [x] `D1`（五次多项式点到点动态激励）：按顺序执行 `--tier low` → `med` → `high`（`conda run -n py313 collect-dynamic --robot xarm7 --regime d1 --tier <tier> --confirm-real`）
- [x] `D2`（5 阶傅里叶 `Mode 1` 周期激励）：按顺序执行 `--tier low` → `med` → `high`（`conda run -n py313 collect-dynamic --robot xarm7 --regime d2 --tier <tier> --confirm-real`）

### `xarm5`（SN: `XF130505D43A02`，IP: `192.168.1.76`，10/10 已入库）
- [x] `S1`（标准 20 姿态回归）：`conda run -n py313 collect-static --robot xarm5 --regime s1 --confirm-real`
- [x] `S2`（30 姿态空间覆盖）：`conda run -n py313 collect-static --robot xarm5 --regime s2 --confirm-real`
- [x] `Q1`（单轴 `2/5/10 °/s` 正反向准静态扫掠）：`conda run -n py313 collect-sweep --robot xarm5 --regime q1 --confirm-real`
- [x] `Q2`（多轴耦合准静态扫掠）：`conda run -n py313 collect-sweep --robot xarm5 --regime q2 --confirm-real`
- [x] `D1`（五次多项式点到点动态激励）：按顺序执行 `--tier low` → `med` → `high`（`conda run -n py313 collect-dynamic --robot xarm5 --regime d1 --tier <tier> --confirm-real`）
- [x] `D2`（5 阶傅里叶 `Mode 1` 周期激励）：按顺序执行 `--tier low` → `med` → `high`（`conda run -n py313 collect-dynamic --robot xarm5 --regime d2 --tier <tier> --confirm-real`）

## 阶段四：数据集汇总冻结与下游对账契约验收（已完成）

- [x] 复核 `datasets/` 下全部 5 机 50 组正式数据集满足 `qa_status == "PASS"` 且零 `mujoco_*` / `genesis_*` 耦合字段
- [x] 生成全局索引 `datasets/INDEX.json`（汇总机型、SN、工况、`619,784` 帧、中位采样率与文件 SHA-256，单文件最大 `8.34 MB`）
- [x] 通过只读接口 `ufactory_dynamics.schema.load_dataset()` 逐组完成 50/50 契约与标定 SHA-256 绑定核验，供 `ufactory_mujoco` 与 `ufactory_genesis` 无冲突消费
- [x] 提交并推送正式数据集冻结版本至私有仓库 `origin/main`
