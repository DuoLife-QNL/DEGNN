import threading
import queue
import logging
import time
from typing import Dict, List, Set, Optional, Callable, Any
import torch
import torch.distributed as dist

class CentralizedCommunicationCoordinator:
    """
    Centralized Communication Coordinator (CCC) to prevent deadlocks in multi-worker environments.
    
    This coordinator ensures all communication operations across different GPUs follow the same order,
    preventing deadlocks caused by different ordering of all-to-all communications.
    """
    
    def __init__(self, rank: int, world_size: int):
        """
        Initialize the coordinator.
        
        Args:
            rank: The rank of current process
            world_size: Total number of processes
        """
        self.rank = rank
        self.world_size = world_size
        self.is_leader = (rank == 0)
        
        # Operation counter for generating unique operation IDs
        self._op_counter = 0
        self._op_counter_lock = threading.Lock()
        
        # Pending operations on this node
        self._pending_ops: Dict[int, Callable] = {}
        self._pending_ops_lock = threading.Lock()
        
        # Set of registered operations waiting for execution
        self._ready_ops: Set[int] = set()
        self._ready_ops_lock = threading.Lock()
        
        # Queue for ordered execution (only used on leader)
        self._execution_queue = queue.Queue() if self.is_leader else None
        
        # Communication channel for coordination
        self._coord_tensor = torch.zeros(1, dtype=torch.int64, device="cuda")
        
        # Start the coordinator thread
        self._stop_flag = False
        self._coordinator_thread = threading.Thread(target=self._coordinator_loop)
        self._coordinator_thread.daemon = True
        self._coordinator_thread.start()
        
        logging.debug(f"[Rank {rank}] CCC initialized")
    
    def _get_next_op_id(self) -> int:
        """Generate a unique operation ID."""
        with self._op_counter_lock:
            op_id = self._op_counter
            self._op_counter += 1
            return op_id
    
    def register_communication(self, worker_name: str, comm_func: Callable) -> int:
        """
        Register a communication operation and get an operation ID.
        
        Args:
            worker_name: Name/ID of the worker registering the communication
            comm_func: The actual communication function to execute
            
        Returns:
            A unique operation ID for this communication
        """
        op_id = self._get_next_op_id()
        
        with self._pending_ops_lock:
            self._pending_ops[op_id] = comm_func
        
        logging.debug(f"[Rank {self.rank}] Worker {worker_name} registered communication op_id={op_id}")
        return op_id
    
    def ready_to_communicate(self, op_id: int):
        """
        Mark an operation as ready for execution.
        
        Args:
            op_id: The operation ID to mark as ready
        """
        with self._ready_ops_lock:
            self._ready_ops.add(op_id)
        
        # If leader, also add to execution queue
        if self.is_leader:
            self._execution_queue.put(op_id)
            logging.debug(f"[Rank {self.rank}] Leader added op_id={op_id} to execution queue")
        
        logging.debug(f"[Rank {self.rank}] Marked op_id={op_id} as ready")
    
    def wait_for_completion(self, op_id: int):
        """
        Wait for a communication operation to complete.
        
        Args:
            op_id: The operation ID to wait for
        """
        while True:
            with self._pending_ops_lock:
                if op_id not in self._pending_ops:
                    break
            time.sleep(0.001)  # Small sleep to avoid spinning
        
        logging.debug(f"[Rank {self.rank}] Completed waiting for op_id={op_id}")
    
    def _coordinator_loop(self):
        """Main loop for the coordinator thread."""
        try:
            while not self._stop_flag:
                if self.is_leader:
                    self._leader_coordination()
                else:
                    self._follower_coordination()
        except Exception as e:
            logging.error(f"[Rank {self.rank}] Error in coordinator thread: {e}")
    
    def _leader_coordination(self):
        """Coordination logic for the leader node."""
        try:
            # Get next operation from queue
            op_id = self._execution_queue.get(timeout=0.1)
            
            # Broadcast the operation ID to all followers
            self._coord_tensor[0] = op_id
            dist.broadcast(self._coord_tensor, src=0)
            
            # Execute the operation locally
            self._execute_operation(op_id)
            
            # Mark queue task as done
            self._execution_queue.task_done()
            
        except queue.Empty:
            # No operations pending, just continue
            pass
    
    def _follower_coordination(self):
        """Coordination logic for follower nodes."""
        # Wait for leader to broadcast the next operation ID
        dist.broadcast(self._coord_tensor, src=0)
        op_id = self._coord_tensor.item()
        
        if op_id >= 0:  # Valid operation ID
            # Check if operation is in ready set
            with self._ready_ops_lock:
                op_ready = op_id in self._ready_ops
            
            if op_ready:
                # Execute the operation
                self._execute_operation(op_id)
            else:
                # Operation not ready yet, wait for it
                logging.debug(f"[Rank {self.rank}] Waiting for op_id={op_id} to become ready")
                while True:
                    with self._ready_ops_lock:
                        if op_id in self._ready_ops:
                            break
                    time.sleep(0.001)  # Small sleep to avoid spinning
                
                # Now execute the operation
                self._execute_operation(op_id)
    
    def _execute_operation(self, op_id: int):
        """Execute a communication operation."""
        # Get the communication function
        with self._pending_ops_lock:
            if op_id not in self._pending_ops:
                logging.warning(f"[Rank {self.rank}] Op_id={op_id} not found in pending ops")
                return
            
            comm_func = self._pending_ops[op_id]
        
        # Execute the communication function
        logging.debug(f"[Rank {self.rank}] Executing op_id={op_id}")
        try:
            comm_func()
            logging.debug(f"[Rank {self.rank}] Successfully executed op_id={op_id}")
        except Exception as e:
            logging.error(f"[Rank {self.rank}] Error executing op_id={op_id}: {e}")
        
        # Remove the operation from pending and ready sets
        with self._pending_ops_lock:
            if op_id in self._pending_ops:
                del self._pending_ops[op_id]
        
        with self._ready_ops_lock:
            if op_id in self._ready_ops:
                self._ready_ops.remove(op_id)
    
    def shutdown(self):
        """Shutdown the coordinator."""
        self._stop_flag = True
        if self._coordinator_thread.is_alive():
            self._coordinator_thread.join(timeout=2.0)
        logging.debug(f"[Rank {self.rank}] CCC shutdown completed")

    def __del__(self):
        """Cleanup when object is destroyed."""
        self.shutdown() 