"""
Scheduler for continuous batching and memory-aware scheduling.

This module implements the core scheduling logic for vLLM Lite,
including request queuing, memory management, and dynamic batching.
"""

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

from vllm_lite.core.sequence import Sequence, SequenceGroup, SequenceStatus
from vllm_lite.attention.block_manager import BlockManager
from vllm_lite.config import SchedulerConfig


class SchedulingPolicy(Enum):
    """Scheduling policy for selecting sequences."""
    FCFS = "fcfs"  # First-come, first-served
    PRIORITY = "priority"  # Priority-based


@dataclass
class SchedulerOutputs:
    """
    Output from the scheduler containing scheduled sequences.
    
    Attributes:
        scheduled_seq_groups: List of sequence groups scheduled for this step
        num_prefill_groups: Number of groups in prefill stage
        num_decode_groups: Number of groups in decode stage
        blocks_to_swap_in: Dict mapping CPU block to GPU block for swap-in
        blocks_to_swap_out: Dict mapping GPU block to CPU block for swap-out
        blocks_to_copy: Dict mapping source block to list of destination blocks
    """
    scheduled_seq_groups: List[SequenceGroup]
    num_prefill_groups: int
    num_decode_groups: int
    blocks_to_swap_in: Dict[int, int]
    blocks_to_swap_out: Dict[int, int]
    blocks_to_copy: Dict[int, List[int]]
    
    def is_empty(self) -> bool:
        """Check if there are no scheduled sequences."""
        return len(self.scheduled_seq_groups) == 0


class Scheduler:
    """
    Scheduler for continuous batching with memory-aware scheduling.
    
    The scheduler maintains three queues:
    - Waiting: New requests waiting to be processed
    - Running: Requests currently being processed
    - Swapped: Requests temporarily moved to CPU due to memory pressure
    
    It implements continuous batching by dynamically batching requests
    based on available memory and scheduling policy.
    """
    
    def __init__(
        self,
        scheduler_config: SchedulerConfig,
        block_manager: BlockManager,
    ):
        """
        Initialize the scheduler.
        
        Args:
            scheduler_config: Scheduler configuration
            block_manager: Block manager for memory management
        """
        self.scheduler_config = scheduler_config
        self.block_manager = block_manager
        
        # Request queues
        self.waiting: List[SequenceGroup] = []
        self.running: List[SequenceGroup] = []
        self.swapped: List[SequenceGroup] = []
    
    def add_sequence_group(self, seq_group: SequenceGroup) -> None:
        """
        Add a new sequence group to the waiting queue.
        
        Args:
            seq_group: Sequence group to add
        """
        self.waiting.append(seq_group)
    
    def abort_sequence_group(self, request_id: str) -> None:
        """
        Abort a sequence group and free its resources.
        
        Args:
            request_id: ID of the request to abort
        """
        # Search in all queues
        for queue in [self.waiting, self.running, self.swapped]:
            for seq_group in queue:
                if seq_group.request_id == request_id:
                    # Free blocks
                    for seq in seq_group.get_sequences():
                        self.block_manager.free(seq)
                    # Remove from queue
                    queue.remove(seq_group)
                    return
    
    def has_unfinished_sequences(self) -> bool:
        """Check if there are any unfinished sequences."""
        return len(self.waiting) > 0 or len(self.running) > 0 or len(self.swapped) > 0
    
    def get_num_unfinished_sequences(self) -> int:
        """Get the number of unfinished sequences."""
        return len(self.waiting) + len(self.running) + len(self.swapped)
    
    def schedule(self) -> SchedulerOutputs:
        """
        Schedule sequences for the next iteration.
        
        Returns:
            SchedulerOutputs containing scheduled sequences and block operations
        """
        # First, handle running sequences
        scheduled_seq_groups: List[SequenceGroup] = []
        blocks_to_swap_in: Dict[int, int] = {}
        blocks_to_swap_out: Dict[int, int] = {}
        blocks_to_copy: Dict[int, List[int]] = {}
        
        # Process running sequences
        running_scheduled = self._schedule_running(
            scheduled_seq_groups, blocks_to_copy
        )
        
        # Process swapped sequences (swap in from CPU to GPU)
        swapped_scheduled = self._schedule_swapped(
            scheduled_seq_groups, blocks_to_swap_in
        )
        
        # Process waiting sequences (prefill new requests)
        waiting_scheduled = self._schedule_waiting(scheduled_seq_groups)
        
        # If memory pressure is high, swap out some running sequences
        if self._is_memory_pressure_high():
            self._swap_out(scheduled_seq_groups, blocks_to_swap_out)
        
        # Count prefill vs decode groups
        num_prefill_groups = waiting_scheduled
        num_decode_groups = running_scheduled + swapped_scheduled
        
        return SchedulerOutputs(
            scheduled_seq_groups=scheduled_seq_groups,
            num_prefill_groups=num_prefill_groups,
            num_decode_groups=num_decode_groups,
            blocks_to_swap_in=blocks_to_swap_in,
            blocks_to_swap_out=blocks_to_swap_out,
            blocks_to_copy=blocks_to_copy,
        )
    
    def _schedule_running(
        self,
        scheduled_seq_groups: List[SequenceGroup],
        blocks_to_copy: Dict[int, List[int]],
    ) -> int:
        """
        Schedule running sequences for decode.
        
        Args:
            scheduled_seq_groups: List to append scheduled groups to
            blocks_to_copy: Dict to populate with block copy operations
            
        Returns:
            Number of running groups scheduled
        """
        num_scheduled = 0
        
        # Process running sequences
        running_queue = self.running.copy()
        
        for seq_group in running_queue:
            # Check if any sequence in the group is finished
            all_finished = all(
                seq.is_finished() for seq in seq_group.get_sequences()
            )
            
            if all_finished:
                # Remove finished sequences
                self._free_sequence_group(seq_group)
                self.running.remove(seq_group)
                continue
            
            # Check if we can allocate blocks for the next token
            can_allocate = True
            for seq in seq_group.get_sequences():
                if seq.is_finished():
                    continue
                if not self.block_manager.can_allocate(seq):
                    can_allocate = False
                    break
            
            if not can_allocate:
                # Cannot allocate, skip for now (may swap out later)
                continue
            
            # Allocate blocks for the next token
            for seq in seq_group.get_sequences():
                if not seq.is_finished():
                    self.block_manager.allocate(seq)
            
            # Handle block copy for forked sequences (e.g., beam search)
            # For now, we don't implement forking
            
            scheduled_seq_groups.append(seq_group)
            num_scheduled += 1
        
        return num_scheduled
    
    def _schedule_swapped(
        self,
        scheduled_seq_groups: List[SequenceGroup],
        blocks_to_swap_in: Dict[int, int],
    ) -> int:
        """
        Schedule swapped sequences to swap back in.
        
        Args:
            scheduled_seq_groups: List to append scheduled groups to
            blocks_to_swap_in: Dict to populate with swap-in operations
            
        Returns:
            Number of swapped groups scheduled
        """
        num_scheduled = 0
        
        # Process swapped sequences in FCFS order
        swapped_queue = self.swapped.copy()
        
        for seq_group in swapped_queue:
            # Check if we can swap in (enough GPU memory)
            can_swap_in = True
            for seq in seq_group.get_sequences():
                if not self.block_manager.can_swap_in(seq):
                    can_swap_in = False
                    break
            
            if not can_swap_in:
                # Not enough memory to swap in
                continue
            
            # Swap in the sequence group
            for seq in seq_group.get_sequences():
                mapping = self.block_manager.swap_in(seq)
                blocks_to_swap_in.update(mapping)
            
            self.swapped.remove(seq_group)
            self.running.append(seq_group)
            scheduled_seq_groups.append(seq_group)
            num_scheduled += 1
        
        return num_scheduled
    
    def _schedule_waiting(
        self,
        scheduled_seq_groups: List[SequenceGroup],
    ) -> int:
        """
        Schedule waiting sequences for prefill.
        
        Args:
            scheduled_seq_groups: List to append scheduled groups to
            
        Returns:
            Number of waiting groups scheduled
        """
        num_scheduled = 0
        
        # Process waiting sequences in FCFS order
        waiting_queue = self.waiting.copy()
        
        for seq_group in waiting_queue:
            # Check if we have enough memory for prefill
            can_allocate = True
            for seq in seq_group.get_sequences():
                if not self.block_manager.can_allocate(seq):
                    can_allocate = False
                    break
            
            if not can_allocate:
                # Not enough memory, stop scheduling new requests
                break
            
            # Check max batch size
            if len(scheduled_seq_groups) >= self.scheduler_config.max_num_seqs:
                break
            
            # Allocate blocks for the prompt
            for seq in seq_group.get_sequences():
                self.block_manager.allocate(seq)
            
            self.waiting.remove(seq_group)
            self.running.append(seq_group)
            scheduled_seq_groups.append(seq_group)
            num_scheduled += 1
        
        return num_scheduled
    
    def _is_memory_pressure_high(self) -> bool:
        """
        Check if memory pressure is high.
        
        Returns:
            True if memory pressure is high, False otherwise
        """
        # Simple heuristic: memory pressure is high if we have less than
        # 20% of GPU blocks available
        num_free_gpu_blocks = self.block_manager.get_num_free_gpu_blocks()
        num_total_gpu_blocks = self.block_manager.num_gpu_blocks
        
        if num_total_gpu_blocks == 0:
            return False
        
        utilization = 1.0 - (num_free_gpu_blocks / num_total_gpu_blocks)
        return utilization > 0.8
    
    def _swap_out(
        self,
        scheduled_seq_groups: List[SequenceGroup],
        blocks_to_swap_out: Dict[int, int],
    ) -> None:
        """
        Swap out some running sequences to free GPU memory.
        
        Args:
            scheduled_seq_groups: List of scheduled groups (may be modified)
            blocks_to_swap_out: Dict to populate with swap-out operations
        """
        # Find running sequences that are not scheduled this iteration
        unscheduled_running = [
            seq_group for seq_group in self.running
            if seq_group not in scheduled_seq_groups
        ]
        
        # Swap out unscheduled running sequences
        for seq_group in unscheduled_running:
            # Check if we can swap out (enough CPU memory)
            can_swap_out = True
            for seq in seq_group.get_sequences():
                if not self.block_manager.can_swap_out(seq):
                    can_swap_out = False
                    break
            
            if not can_swap_out:
                continue
            
            # Swap out the sequence group
            for seq in seq_group.get_sequences():
                mapping = self.block_manager.swap_out(seq)
                blocks_to_swap_out.update(mapping)
            
            self.running.remove(seq_group)
            self.swapped.append(seq_group)
    
    def _free_sequence_group(self, seq_group: SequenceGroup) -> None:
        """
        Free resources for a finished sequence group.
        
        Args:
            seq_group: Sequence group to free
        """
        for seq in seq_group.get_sequences():
            self.block_manager.free(seq)
    
    def free_finished_sequence_groups(self) -> None:
        """Free all finished sequence groups."""
        # Check running queue
        for seq_group in self.running.copy():
            if seq_group.is_finished():
                self._free_sequence_group(seq_group)
                self.running.remove(seq_group)
