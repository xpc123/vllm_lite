# vLLM Lite 文档目录

## 📚 文档列表

### 入门指南
- **[quickstart.md](quickstart.md)** - 快速开始指南
  - 安装步骤
  - 基础示例
  - 常见问题

### 架构设计
- **[architecture.md](architecture.md)** - 系统架构详解
  - 整体架构
  - 模块设计
  - 数据流程

### 核心技术
- **[paged_attention.md](paged_attention.md)** - PagedAttention 详解
  - 基本原理
  - 实现细节
  - 性能优化
  
- **[continuous_batching.md](continuous_batching.md)** - Continuous Batching 详解
  - 动态批处理原理
  - 调度策略
  - 优势分析

## 📖 阅读顺序建议

1. **新手入门**：
   - README.md（项目根目录）→ quickstart.md

2. **深入理解**：
   - architecture.md → paged_attention.md → continuous_batching.md

3. **实践学习**：
   - 阅读 examples/ 目录下的示例代码
   - 运行 tests/ 目录下的单元测试

## 🎯 文档维护原则

本项目遵循"精简实用"的文档原则：
- ✅ 保留核心技术文档
- ✅ 注重实践和示例
- ❌ 避免冗余和重复
- ❌ 不维护过程性文档

## 📝 贡献文档

如需改进文档，请：
1. Fork 项目
2. 修改相应文档
3. 提交 Pull Request

---

最后更新：2025-12-03
