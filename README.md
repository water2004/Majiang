# Mahjong AI

一个用于训练麻将弃牌价值模型的简化 AI 项目。代码现在按包结构组织，核心逻辑都在 `mahjong_ai/` 下，旧的根目录散装训练脚本已经移除。

## 项目结构

```text
mahjong_ai/
  agent.py                 # AI 玩家策略封装
  features.py              # 统一动作状态、奖励、未来价值估计
  game.py                  # 牌计数器和牌墙
  model.py                 # ActionValueNetwork 模型
  replay.py                # 优先经验回放
  rules.py                 # Rust 规则扩展的统一 Python 接口
  _rules.pyd               # PyO3 abi3 规则热路径扩展
  training/
    supervised.py          # 监督 warm-start 训练入口
    self_play.py           # 自博弈强化训练入口
  evaluation.py            # 模型对战评估入口
  monitor.py               # 训练历史监控入口
  web_app.py               # 本地 Web 推荐界面
  assets/web/              # Web 界面静态资源

rust_extension/
  Cargo.toml               # Rust/PyO3 规则扩展配置
  pyproject.toml           # maturin 构建配置
  src/lib.rs               # 规则热路径实现

*.ps1                      # 根目录便捷脚本
artifacts/                 # 训练输出、权重、日志，默认不进 git
tests/                     # 基础规则和训练入口测试
```

## 环境

当前项目使用本地虚拟环境：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

规则热路径由 Rust/PyO3 扩展提供，使用 `maturin` 构建为 abi3 wheel。这样在同一 Windows 架构上切换 CPython 3.11/3.12/3.13 时通常不需要重编规则扩展：

```powershell
maturin develop --release --manifest-path rust_extension\Cargo.toml --skip-install
```

构建产物会输出到 `mahjong_ai/_rules.pyd`；wheel 标签为 `cp38-abi3-win_amd64`。

## 使用

根目录提供了常用脚本，推荐日常直接用这些：

```powershell
.\build_rules.ps1
.\train_supervised.ps1
.\train_self_play.ps1
```

第一次想快速确认环境和训练链路，可以跑 smoke：

```powershell
.\train_smoke.ps1
```

显存较小时可以调低并行度：

```powershell
.\train_self_play.ps1 -Epochs 200 -ParallelGames 8 -InferenceBatchSize 4096
```

脚本底层仍然调用包入口；需要临时传高级参数时，直接追加到底层参数：

```powershell
.\train_self_play.ps1 -Epochs 100 --epsilon-start 0.25 --seed 7
```

等价的完整包入口如下。先训练监督基座模型：

```powershell
.\.venv\Scripts\python.exe -m mahjong_ai.training.supervised
```

监督 warm-start 默认会先生成一份固定标签数据集，并在每个 epoch 重新洗牌复用；标签仍由 Rust full `hand_potential` 计算。想每个 epoch 重新采样新手牌时可以打开：

```powershell
.\train_supervised.ps1 -RegenerateDataEachEpoch
```

再跑自博弈训练：

```powershell
.\.venv\Scripts\python.exe -m mahjong_ai.training.self_play
```

自博弈默认会用 `--parallel-games 16` 做多局 lockstep 模拟，把多局候选弃牌和未来价值估计合并成批量 GPU 推理；规则热路径由 Rust 扩展处理。显存较小时可以调小批量：

```powershell
.\.venv\Scripts\python.exe -m mahjong_ai.training.self_play --parallel-games 8 --inference-batch-size 4096
```

Rust 规则的大批量奖励会使用 Rayon 多线程，小批量会保持单线程以复用热缓存、避免线程调度开销。默认线程数由 Rayon 自动选择；想限制 CPU 占用时可以传：

```powershell
.\train_self_play.ps1 -RuleThreads 4
.\train_supervised.ps1 -RuleThreads 4
```

默认自博弈还会用 `--ready-start-rate 0.35` 做少量听牌开局 curriculum。纯随机完整局在当前简化规则下胡牌极稀疏，`finished_rate` 很容易长期为 0；这个 curriculum 能让训练早期稳定看到终局奖励。想观察纯随机完整局时可以显式关闭：

```powershell
.\train_self_play.ps1 -ReadyStartRate 0
```

训练历史会记录 `finished_rate`、`loss`、`avg_reward` 和 `games_per_second`；默认曲线会展示 loss、完局率和平均奖励，吞吐量保留在历史文件里用于排查性能。

只想测 self-play 采样吞吐、不保存任何模型或训练状态时，可以跑：

```powershell
.\benchmark_self_play.ps1 -Games 64 -ParallelGames 16 -RuleThreads 8
```

训练会同时保存普通模型权重和完整训练状态。普通权重如 `self_play_model.pth` 仍用于评估和 GUI；完整训练状态默认保存为同目录的 `self_play_model.resume.pth`，里面包含模型、target net、optimizer、scheduler、replay buffer、历史曲线和随机数状态。中断后继续自博弈：

当前模型状态已经包含副露数、听牌锁手和本轮摸牌上下文，旧版 69 维 checkpoint 不能继续加载；升级后需要重新跑监督预训练/自博弈生成新的 `base_model.pth` 和 `self_play_model.pth`。

```powershell
.\train_self_play.ps1 -Epochs 2000 -ResumeFrom artifacts\checkpoints\self_play_model.resume.pth
```

保存 checkpoint 时会先写临时文件，再原子替换正式文件，并保留上一份为 `.bak`。如果完整训练状态已经损坏且没有可读 `.bak`，可以从最新普通模型权重重新开始自博弈：

```powershell
.\train_self_play.ps1 -Epochs 100000 -BaseCheckpoint artifacts\checkpoints\self_play_model.pth
```

想在恢复时加大 replay buffer，可以把 `-Capacity` 调大；不能调小，因为那会丢 replay 经验。

`-Epochs` 表示目标总 epoch 数，不是“再跑多少轮”。例如 checkpoint 已跑到 300，传 `-Epochs 2000` 会继续跑 301 到 2000；想加训就把目标调大。监督训练也支持同样的完整状态恢复：

```powershell
.\train_supervised.ps1 -Epochs 500 -ResumeFrom artifacts\checkpoints\base_model_final.resume.pth
```

中间奖励使用 Rust 规则势函数塑形：`hand_potential` 会计算标准型、七对子、十三幺里的最小向听数，并统计能降低向听数的 live ukeire 类型数和剩余张数；听牌时统计真实胡牌张。弃牌奖励比较当前手牌所有合法弃牌里的最佳势函数分数和实际弃牌后的势函数分数，终局胜负奖励仍然是主信号。训练代码不再使用手写 pattern/near-win 启发式分数。

评估候选模型：

```powershell
.\evaluate.ps1 -Games 100

.\.venv\Scripts\python.exe -m mahjong_ai.evaluation --candidate artifacts\checkpoints\self_play_model.pth --baseline artifacts\checkpoints\base_model.pth --games 1000
```

查看训练历史：

```powershell
.\monitor.ps1

.\.venv\Scripts\python.exe -m mahjong_ai.monitor
```

本地 Web 推荐界面会加载当前自博弈模型。界面按真实使用场景设计：底部是自己的手牌牌架，中央是牌河，上方是快速录入牌库；模型会把推荐弃牌直接高亮在手牌上：

```powershell
.\start_web.ps1 -Open
```

不要直接双击 `index.html` 或用 `file://` 打开页面；浏览器会禁止页面读取本地模型文件，导致模型一直不可用。本地测试请用上面的脚本通过 HTTP 打开。

Web 界面的推荐推理在浏览器里完成：启动脚本会先把 `artifacts\checkpoints\self_play_model.pth` 导出成 `mahjong_ai\assets\web\model\manifest.json` 和 `weights.bin`，然后前端用纯 JS/CPU 推理。Python 进程只负责静态文件服务，不参与每次推荐计算。训练出新模型后也可以单独导出：

```powershell
.\export_web_model.ps1 -Checkpoint artifacts\checkpoints\self_play_model.pth
```

常用操作：

- `H` / `D` / `R`：切换摸牌、别人弃牌、修正模式
- 点击上方牌库：按当前模式加入手牌、记录别人弃牌或修正误输入
- 点击底部手牌：直接打出这张牌并加入牌河
- 点击右侧推荐：打出对应手牌
- 文本输入：支持 `123m456s789p`、`东南西中` 这类写法
- `Backspace`：撤销
- `Esc`：清空
- `Space`：重新计算推荐

如果要指定模型：

```powershell
.\start_web.ps1 -Checkpoint artifacts\checkpoints\self_play_model.pth -Open
```

生成可发布的静态网页：

```powershell
.\deploy_web.ps1
```

脚本会把浏览器界面和当前已导出的 Web 模型复制到 `dist/`，并检查模型权重尺寸和 JS 语法。部署时让 Nginx 的 `root` 指向这个 `dist` 目录即可。如果要用某个 checkpoint 直接生成发布包，而不改源码里的前端模型：

```powershell
.\deploy_web.ps1 -Checkpoint artifacts\checkpoints\self_play_model.pth
```

本地预览发布包：

```powershell
.\preview_dist.ps1 -Build
```

## 输出约定

所有训练产物默认写入 `artifacts/`：

- `artifacts/checkpoints/`：模型权重
- `artifacts/logs/`：训练历史
- `artifacts/plots/`：训练曲线图

`artifacts/` 默认被 `.gitignore` 忽略。旧权重已经放到 `artifacts/checkpoints/legacy_best_base_model.pth`，它可能和当前新模型架构不兼容，只作为历史备份保留。

## 验证

```powershell
.\test.ps1

.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m compileall mahjong_ai tests
cargo check --manifest-path rust_extension\Cargo.toml
```
