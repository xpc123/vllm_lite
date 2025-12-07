"""
内存块管理器 (Block Manager)

这是 vLLM 的核心创新之一:PagedAttention 的内存管理。

核心思想:
将 KV Cache 分成固定大小的块(blocks),类似操作系统的虚拟内存分页机制。
- 逻辑块(Logical Block): 序列视角的连续块
- 物理块(Physical Block): GPU显存中的实际块

优势:
1. 消除内存碎片
2. 按需分配,节省内存
3. 支持内存共享(如前缀缓存)

示例:
    假设 block_size=16, 序列长度=35
    
    逻辑视图:
    [Token 0-15] [Token 16-31] [Token 32-34]
     逻辑块0      逻辑块1       逻辑块2
    
    物理视图(映射表):
    逻辑块0 -> 物理块3
    逻辑块1 -> 物理块7
    逻辑块2 -> 物理块1
"""
from typing import List, Dict, Set, Optional, Tuple
from dataclasses import dataclass
import torch


@dataclass
class PhysicalBlock:
    """物理内存块。
    
    Attributes:
        block_id: 块的唯一ID
        device: 所在设备 ("cuda" or "cpu")
        ref_count: 引用计数(用于共享)
    """
    block_id: int
    device: str = "cuda"
    ref_count: int = 0
    
    def __repr__(self) -> str:
        return (
            f"PhysicalBlock(id={self.block_id}, "
            f"device={self.device}, ref_count={self.ref_count})"
        )


class BlockAllocator:
    """物理块分配器。
    
    管理物理内存块的分配和释放。
    
    Attributes:
        device: 设备类型
        num_blocks: 总块数
        block_size: 每块大小(tokens)
    
    Example:
        >>> allocator = BlockAllocator("cuda", num_blocks=100, block_size=16)
        >>> block_id = allocator.allocate()
        >>> allocator.free(block_id)
    """
    
    def __init__(
        self,
        device: str,
        num_blocks: int,
        block_size: int,
    ):
        """初始化分配器。
        
        Args:
            device: 设备类型 ("cuda" or "cpu")
            num_blocks: 总块数
            block_size: 每块大小
        """
        self.device = device
        self.num_blocks = num_blocks
        self.block_size = block_size
        
        # 创建所有物理块
        self.blocks: List[PhysicalBlock] = []
        for i in range(num_blocks):
            self.blocks.append(PhysicalBlock(block_id=i, device=device))
        
        # 空闲块ID集合
        self.free_block_ids: Set[int] = set(range(num_blocks))
    
    def allocate(self) -> Optional[int]:
        """分配一个物理块。
        
        Returns:
            分配的块ID,如果没有可用块则返回None
        
        Example:
            >>> allocator = BlockAllocator("cuda", 10, 16)
            >>> block_id = allocator.allocate()
            >>> assert block_id is not None
        """
        if not self.free_block_ids:
            return None
        
        block_id = self.free_block_ids.pop()
        block = self.blocks[block_id]
        block.ref_count += 1
        return block_id
    
    def free(self, block_id: int):
        """释放一个物理块。
        
        Args:
            block_id: 要释放的块ID
        """
        if block_id < 0 or block_id >= self.num_blocks:
            raise ValueError(f"Invalid block_id: {block_id}")
        
        block = self.blocks[block_id]
        if block.ref_count == 0:
            raise ValueError(f"Block {block_id} is not allocated")
        
        block.ref_count -= 1
        if block.ref_count == 0:
            self.free_block_ids.add(block_id)
    
    def get_num_free_blocks(self) -> int:
        """返回空闲块数量。"""
        return len(self.free_block_ids)
    
    def get_num_total_blocks(self) -> int:
        """返回总块数。"""
        return self.num_blocks


class BlockTable:
    """块表:逻辑块到物理块的映射。
    
    每个序列都有自己的块表,记录其使用的物理块。
    
    Example:
        >>> table = BlockTable(block_size=16)
        >>> table.append_physical_block(3)  # 逻辑块0 -> 物理块3
        >>> table.append_physical_block(7)  # 逻辑块1 -> 物理块7
        >>> assert table.get_physical_blocks() == [3, 7]
    """
    
    def __init__(self, block_size: int):
        """初始化块表。
        
        Args:
            block_size: 块大小
        """
        self.block_size = block_size
        self._physical_blocks: List[int] = []
    
    def append_physical_block(self, block_id: int):
        """添加一个物理块。"""
        self._physical_blocks.append(block_id)
    
    def get_physical_blocks(self) -> List[int]:
        """返回所有物理块ID。"""
        return self._physical_blocks.copy()
    
    def get_num_blocks(self) -> int:
        """返回块数量。"""
        return len(self._physical_blocks)
    
    def __len__(self) -> int:
        return len(self._physical_blocks)
    
    def __getitem__(self, idx: int) -> int:
        return self._physical_blocks[idx]


class BlockSpaceManager:
    """块空间管理器。
    
    这是 PagedAttention 的核心组件,负责:
    1. 为序列分配/释放物理块
    2. 维护序列的块表(block table)
    3. 管理 GPU 和 CPU 内存
    
    核心方法:
    - allocate(): 为序列分配块
    - free(): 释放序列的块
    - can_allocate(): 检查是否有足够内存
    - get_block_table(): 获取序列的块表
    
    Example:
        >>> manager = BlockSpaceManager(
        ...     block_size=16,
        ...     num_gpu_blocks=100,
        ...     num_cpu_blocks=10
        ... )
        >>> # 分配块
        >>> can_allocate = manager.can_allocate(seq_group)
        >>> if can_allocate:
        ...     manager.allocate(seq_group)
        >>> # 获取块表
        >>> block_table = manager.get_block_table(seq_id)
    """
    
    def __init__(
        self,
        block_size: int,
        num_gpu_blocks: int,
        num_cpu_blocks: int = 0,
    ):
        """初始化块空间管理器。
        
        Args:
            block_size: 每块大小(tokens数)
            num_gpu_blocks: GPU物理块数量
            num_cpu_blocks: CPU物理块数量(用于swap)
        """
        self.block_size = block_size
        self._num_gpu_blocks = num_gpu_blocks
        self._num_cpu_blocks = num_cpu_blocks
        
        # 创建 GPU 和 CPU 分配器
        self.gpu_allocator = BlockAllocator(
            device="cuda",
            num_blocks=num_gpu_blocks,
            block_size=block_size,
        )
        
        if num_cpu_blocks > 0:
            self.cpu_allocator = BlockAllocator(
                device="cpu",
                num_blocks=num_cpu_blocks,
                block_size=block_size,
            )
        else:
            self.cpu_allocator = None
        
        # 序列ID -> 块表
        self.block_tables: Dict[int, BlockTable] = {}
    
    @property
    def num_gpu_blocks(self) -> int:
        """返回 GPU 块总数。"""
        return self._num_gpu_blocks
    
    @property
    def num_cpu_blocks(self) -> int:
        """返回 CPU 块总数。"""
        return self._num_cpu_blocks
    
    def get_num_free_gpu_blocks(self) -> int:
        """返回空闲 GPU 块数量。"""
        return self.gpu_allocator.get_num_free_blocks()
    
    def can_allocate(self, seq_group: "SequenceGroup") -> bool:  # type: ignore
        """检查是否能为序列组分配块。
        
        Args:
            seq_group: 序列组
            
        Returns:
            如果有足够内存则返回True
        """
        # 计算需要的新块数
        num_required_blocks = 0
        for seq in seq_group.get_seqs():
            # 当前需要的块数
            num_needed = (len(seq) + self.block_size - 1) // self.block_size
            # 已分配的块数
            num_allocated = len(self.block_tables.get(seq.seq_id, []))
            # 需要新分配的块数
            num_required_blocks += max(0, num_needed - num_allocated)
        
        # 检查是否有足够的空闲块
        num_free_gpu_blocks = self.gpu_allocator.get_num_free_blocks()
        return num_free_gpu_blocks >= num_required_blocks
    
    def allocate(self, seq_group: "SequenceGroup"):  # type: ignore
        """为序列组分配块。
        
        Args:
            seq_group: 序列组
        
        Raises:
            RuntimeError: 如果内存不足
        """
        for seq in seq_group.get_seqs():
            self._allocate_sequence(seq)
    
    def _allocate_sequence(self, seq: "Sequence"):  # type: ignore
        """为单个序列分配块。
        
        Args:
            seq: 序列
        """
        seq_id = seq.seq_id
        
        # 获取或创建块表
        if seq_id not in self.block_tables:
            self.block_tables[seq_id] = BlockTable(self.block_size)
        
        block_table = self.block_tables[seq_id]
        
        # 计算需要的总块数
        num_needed_blocks = (len(seq) + self.block_size - 1) // self.block_size
        num_allocated_blocks = len(block_table)
        
        # 分配新块
        for _ in range(num_needed_blocks - num_allocated_blocks):
            block_id = self.gpu_allocator.allocate()
            if block_id is None:
                raise RuntimeError(
                    f"Out of memory: cannot allocate block for seq {seq_id}"
                )
            block_table.append_physical_block(block_id)
    
    def can_append_slot(self, seq_group: "SequenceGroup") -> bool:  # type: ignore
        """检查是否可以为序列组添加一个新token。
        
        Args:
            seq_group: 序列组
            
        Returns:
            如果有足够空间则返回True
        """
        # 对于每个序列,检查是否需要新块
        num_required_blocks = 0
        for seq in seq_group.get_seqs():
            # 当前长度
            current_len = len(seq)
            # 添加一个token后的长度
            new_len = current_len + 1
            
            # 计算块数
            current_blocks = (current_len + self.block_size - 1) // self.block_size
            new_blocks = (new_len + self.block_size - 1) // self.block_size
            
            if new_blocks > current_blocks:
                num_required_blocks += 1
        
        num_free_gpu_blocks = self.gpu_allocator.get_num_free_blocks()
        return num_free_gpu_blocks >= num_required_blocks
    
    def append_slot(self, seq: "Sequence"):  # type: ignore
        """为序列添加一个slot(在生成新token后调用)。
        
        Args:
            seq: 序列
        """
        # 检查是否需要新块
        current_len = len(seq)
        num_needed_blocks = (current_len + self.block_size - 1) // self.block_size
        
        block_table = self.block_tables[seq.seq_id]
        
        if len(block_table) < num_needed_blocks:
            # 需要新块
            block_id = self.gpu_allocator.allocate()
            if block_id is None:
                raise RuntimeError(
                    f"Out of memory: cannot allocate block for seq {seq.seq_id}"
                )
            block_table.append_physical_block(block_id)
    
    def free(self, seq: "Sequence"):  # type: ignore
        """释放序列占用的块。
        
        Args:
            seq: 序列
        """
        seq_id = seq.seq_id
        if seq_id not in self.block_tables:
            return
        
        block_table = self.block_tables[seq_id]
        for block_id in block_table.get_physical_blocks():
            self.gpu_allocator.free(block_id)
        
        del self.block_tables[seq_id]
    
    def get_block_table(self, seq: "Sequence") -> List[int]:  # type: ignore
        """获取序列的块表。
        
        Args:
            seq: 序列
            
        Returns:
            物理块ID列表
        """
        block_table = self.block_tables.get(seq.seq_id)
        if block_table is None:
            return []
        return block_table.get_physical_blocks()
    
    def get_num_free_gpu_blocks(self) -> int:
        """返回空闲GPU块数量。"""
        return self.gpu_allocator.get_num_free_blocks()
    
    def get_num_free_cpu_blocks(self) -> int:
        """返回空闲CPU块数量。"""
        if self.cpu_allocator is None:
            return 0
        return self.cpu_allocator.get_num_free_blocks()


# 别名，保持与旧代码兼容
BlockManager = BlockSpaceManager
