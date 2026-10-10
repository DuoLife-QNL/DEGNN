# Profiler 配置说明

本目录包含了 PyTorch Profiler 的配置文件，用于性能分析和调试。

## 配置文件

- `prof.yaml`: 启用 Profiler 的配置
- `no_prof.yaml`: 禁用 Profiler 的配置

## 参数说明

### 基本参数

- `profiling`: 是否启用 Profiler (true/false)
- `acclog`: 是否启用累积日志记录 (true/false)
- `cuda_sync`: 计时操作是否启用 CUDA 同步 (true/false， 默认：false)

### Profiler 调度参数 (schedule)

- `skip_first`: 跳过前几次迭代 (默认: 300)
- `wait`: 等待阶段的迭代次数 (默认: 100)
- `warmup`: 预热阶段的迭代次数 (默认: 100)
- `active`: 活跃阶段的迭代次数 (默认: 10)
- `repeat`: 重复次数 (默认: 1)

### Profiler 选项

- `with_stack`: 是否记录调用栈信息 (true/false)
- `with_modules`: 是否记录模块信息 (true/false)
- `profile_memory`: 是否分析内存使用 (true/false)
- `record_shapes`: 是否记录张量形状 (true/false)

### 分析活动 (activities)

- `cpu`: 是否分析 CPU 活动 (true/false)
- `cuda`: 是否分析 CUDA 活动 (true/false)

## 使用示例

在 Hydra 配置中，可以通过以下方式覆盖默认配置：

```yaml
# 修改 Profiler 调度参数
run_env.prof.schedule.skip_first: 100
run_env.prof.schedule.wait: 50
run_env.prof.schedule.warmup: 50
run_env.prof.schedule.active: 20

# 修改 Profiler 选项
run_env.prof.with_stack: false
run_env.prof.profile_memory: true

# 修改分析活动
run_env.prof.activities.cpu: true
run_env.prof.activities.cuda: false
```

也可以在命令行中直接指定：

```bash
python train.py run_env.prof.schedule.active=20 run_env.prof.with_stack=false
``` 