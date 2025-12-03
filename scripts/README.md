# Scripts Directory

实用脚本工具集。

## 📁 脚本说明

### 安装和设置

#### `setup.sh` (bash/zsh)
快速安装脚本（适用于 bash/zsh shell）
```bash
./scripts/setup.sh
```

#### `setup.csh` (csh/tcsh)
快速安装脚本（适用于 csh/tcsh shell）
```csh
./scripts/setup.csh
```

**功能**：
- 创建虚拟环境
- 安装依赖
- 安装包（开发模式）
- 验证安装

---

### 验证和测试

#### `verify_system.py`
系统验证脚本
```bash
python scripts/verify_system.py
```

**功能**：
- 检查所有模块导入
- 验证基本功能
- 确认配置正确

#### `test.py`
简化的测试运行器
```bash
python scripts/test.py
```

等同于：
```bash
pytest tests/ -v --tb=short
```

#### `run_tests.py`
详细的测试运行器（提供多种测试选项）
```bash
# 运行所有测试
python scripts/run_tests.py

# 只运行单元测试
python -c "from scripts.run_tests import run_unit_tests; run_unit_tests()"

# 只运行集成测试
python -c "from scripts.run_tests import run_integration_tests; run_integration_tests()"
```

---

## 🚀 快速开始

### 初次安装
```bash
# Bash/Zsh 用户
./scripts/setup.sh

# Csh/Tcsh 用户
./scripts/setup.csh
```

### 日常开发
```bash
# 激活环境
source venv/bin/activate.csh  # 或 source venv/bin/activate

# 验证系统
python scripts/verify_system.py

# 运行测试
python scripts/test.py
# 或直接用 pytest
pytest tests/ -v

# 运行示例
python examples/basic_inference.py
```

---

## 📝 直接使用 pytest

推荐直接使用 pytest（更灵活）：

```bash
# 运行所有测试
pytest tests/ -v

# 运行特定文件
pytest tests/test_block_manager.py -v

# 运行特定测试
pytest tests/test_sequence.py::test_sequence_creation -v

# 显示详细输出
pytest tests/ -vv

# 失败时进入调试
pytest tests/ --pdb

# 只运行失败的测试
pytest tests/ --lf

# 生成覆盖率报告
pytest tests/ --cov=vllm_lite --cov-report=html
```

---

## 🔧 自定义脚本

您可以在此目录添加自己的工具脚本：
- 性能分析脚本
- 数据生成脚本
- 模型下载脚本
- 等等

---

更新时间：2025-12-03
