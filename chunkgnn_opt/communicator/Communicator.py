from typing import List, Tuple
from typing import NamedTuple
import os
import ifaddr
import torch
import torch.distributed as dist
from torch.distributed import Work
from loaders import DeviceHandler
from omegaconf import DictConfig

class SocketInfo(NamedTuple):
    name: str
    ip_addr: str

class ChunkGNNCommunicator(object):
    _device_handler: DeviceHandler
    _master_ip_address: str
    _master_port_number: int
    _backend: str = 'nccl'

    def __init__(self, conf: DictConfig, device_handler: DeviceHandler) -> None:
        self._master_ip_address = conf.run_env.comm.ip_address
        self._master_port_number = conf.run_env.comm.master_port
        self._device_handler = device_handler

        self.__init_process()

    @property
    def rank(self):
        return self._device_handler.rank
    
    @property
    def device(self):
        return self._device_handler.device
    
    @property
    def world_size(self):
        return self._device_handler.num_gpus
    
    def __init_process(self):
        assert self._backend in ['nccl'],\
            'currently only support nccl'

        if not dist.is_initialized():
            os.environ['MASTER_ADDR'] = self._master_ip_address
            os.environ['MASTER_PORT'] = str(self._master_port_number)

            socket = self._get_socket()
            os.environ['NCCL_SOCKET_IFNAME'] = socket.name
            try:
                dist.init_process_group(
                    backend=self._backend, 
                    rank=self.rank, world_size=self.world_size)
            except:
                raise RuntimeError
        else:
            assert dist.get_backend() in ['nccl'],\
                'backend must be nccl'


    def _get_socket(self) -> SocketInfo:
        """
        Gets the socket on the current host. If preffered socket is not specified using SAR_SOCKET_NAME
        environment variable, the function returns the first available socket from `ifaddr.get_adapters()`
        
        :returns: Preffered or the first available socket
        """
        adaps = ifaddr.get_adapters()
        preferred_socket = os.environ.get("SAR_SOCKET_NAME")
        if preferred_socket is not None:
            adaps = list(filter(lambda x: x.nice_name == preferred_socket, adaps))
            if not adaps:
                raise ValueError(f'Socket with given name: "{preferred_socket}" was not found.')
        else:
            adaps = list(filter(lambda x: x.nice_name != "lo", adaps))
        return SocketInfo(adaps[0].nice_name, adaps[0].ips[0].ip)
    

    def exchange_single_number(self, send_nums: List) -> List:
        """
        Send a single number to other ranks. 

        @comm_vol: A list indicating the number send to each rank. The length of send_nums should be consistent with the world size

        --Returns--
        A list of numbers received from other ranks
        """
        send_tensors = [torch.tensor([send_nums[rank]], dtype=torch.int32, device=self.device) for rank in range(self.world_size)]
        recv_tensors = [torch.empty(1, dtype=torch.int32, device=self.device) for _ in range(self.world_size)]
        dist.all_to_all(recv_tensors, send_tensors)
        return [x.item() for x in recv_tensors]
    
    def exchange_1D_tensors(self, send_tensors: List, size: List, async_comm: bool = False) -> Tuple[List, Work]:
        """
        Exchange 1D tensors. The exchanging tensors should have size of x, where x is variable for different workers. 

        @send_tensors: the tensor to send to each remote rank.
        @size: a list indicating the size of tensors to be received from each rank. The length of size should be consistent with the world size.
        """
        send_tensors = [x.new(x.size()[0]) if x.numel() == 0 else x for x in send_tensors]
        send_tensors = [x.to(self.device) for x in send_tensors]
        recv_tensors = [torch.empty([size[rank]], dtype=send_tensors[0].dtype, device=self.device) for rank in range(self.world_size)]
        comm = dist.all_to_all(recv_tensors, send_tensors, async_op=async_comm)
        return recv_tensors, comm

    def _exchange_2D_tensors_e(self, send_tensors: List, size_1d: int, sizes_2d: List) -> List:
        """
        Exchange tensors among workers. The exchanging tensors should size of size_1d * x, where x is variable for different workers. (Used for edge-like tensors for multiple edges.)
        
        @send_tensors: the tensor to send to each remote rank.
        @size_1d: the size of first dimension of the tensors to be received from each remote rank
        @size_2d: a list indicating the size of second dimension of the tensors to be sent to each rank. The length of size_2d should be consistent with the world size.
        """
        send_tensors = [x.new(size_1d, *x.size()[1:]) if x.numel() == 0 else x for x in send_tensors]
        send_tensors = [x.to(self.device) for x in send_tensors]
        recv_tensors = [torch.empty([size_1d, sizes_2d[rank]], dtype=send_tensors[0].dtype, device=self.device) for rank in range(self.world_size)]
        dist.all_to_all(recv_tensors, send_tensors)
        return recv_tensors
    
    def _exchange_2D_tensors_f(self, send_tensors: List, size_1d: List, size_2d: int, async_op: bool) -> Tuple[List, Work]:
        """
        Exchange tensors among workers. The exchanging tensors should size of x * size_2d, where x is variable for different workers. (Used for feature-like tensors for multiple nodes.)
        
        @send_tensors: the tensor to send to each remote rank.
        @size_1d: a list indicating the size of first dimension of the tensors to be received from each rank. The length of size_1d should be consistent with the world size.
        @size_2d: the size of second dimension of the tensors to be sent to each rank.
        """
        send_tensors = [x.new(x.size()[0], size_2d) if x.numel() == 0 else x for x in send_tensors]
        send_tensors = [x.to(self.device) for x in send_tensors]
        recv_tensors = [torch.empty([size_1d[rank], size_2d], dtype=send_tensors[0].dtype, device=self.device) for rank in range(self.world_size)]
        
        work = dist.all_to_all(recv_tensors, send_tensors, async_op=async_op)
        return recv_tensors, work
    
    def _exchange_3D_tensors(self, send_tensors: List, size_1d: List, size_2d: int, size_3d: int) -> List:
        """
        Exchange 3D tensors. The exchanging tensors should have size of x * F * L, where F and L are constants, and x is variable. 

        @send_tensors: the tensor to send to each remote rank.
        @size_1d: the size of first dimension of the tensors to be received from each rank. The length of size_1d should be consistent with the world size.
        @size_2d: the size of second dimension of the tensors to be sent to each rank.
        @size_3d: the size of third dimension of the tensors to be sent to each rank.
        """
        send_tensors = [x.new(0, *x.size()[1:]) if x.numel() == 0 else x for x in send_tensors]
        send_tensors = [x.to(self.device) for x in send_tensors]
        recv_tensors = [torch.empty([size_1d[rank], size_2d, size_3d], dtype=send_tensors[0].dtype, device=self.device) for rank in range(self.world_size)]
        dist.all_to_all(recv_tensors, send_tensors)
        return recv_tensors
    
    def exchange_edges(
            self, send_edges: List[Tuple[torch.Tensor, torch.Tensor]]
        ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Send edges to other ranks. 

        @send_edges: A list of edges to send to each rank. The length of send_edges should be consistent with the world size. Each element in send_edges is a tensor with dimension of 2 * E, where E is the number of edges to send. 

        --Returns--
        A list of edges received from other ranks
        """
        send_edges = [torch.stack([u_global, v_global], dim=0) for u_global, v_global in send_edges]
        num_send_edges = [x.size(1) for x in send_edges]
        num_recv_edges = self.exchange_comm_vol(num_send_edges)
        recv_edges = self._exchange_2D_tensors_e(send_edges, 2, num_recv_edges)
        recv_edges = [torch.split(x, 1, dim=0) for x in recv_edges]
        def squeeze(x):
            return torch.squeeze(x, dim=0)
        recv_edges = [[squeeze(u_global), squeeze(v_global)] for u_global, v_global in recv_edges]
        return recv_edges
    
    def exchange_nodes(self, send_nodes: List, size: int = None, async_comm: bool = False) -> Tuple[List, Work]:
        """
        Send node IDs to other ranks.

        @send_nodes: A list of node IDs to send to each rank. The length of send_nodes should be consistent with the world size. Each element in send_nodes is a tensor with dimension of 1 * N, where N is the number of nodes to send. send_nodes[i] indicates the node IDs to send to rank i.
        """
        if size is None: 
            num_send_nodes = [x.size(0) for x in send_nodes]
            num_recv_nodes = self.exchange_comm_vol(num_send_nodes)
        else:
            num_recv_nodes = [size for _ in range(self.world_size)]
        recv_nodes, comm =self.exchange_1D_tensors(send_nodes, num_recv_nodes, async_comm)
        return recv_nodes, comm

    def exchange_embeddings_multi_layer(self, send_embeddings: List) -> List:
        """
        Send node embeddings to other ranks.

        @send_embeddings: A list of node embeddings to send to each rank. The length of send_embeddings should be consistent with the world size. Each element in send_embeddings is a tensor with dimension of N * F * L, where N is the number of nodes to send, F is the feature dimension, L is the number of GNN layers. F and L are constants, N is a variable with may be different with respect to different ranks. send_embeddings[i] indicates the embeddings to send to rank i.
        """
        num_send_nodes = [x.size(0) for x in send_embeddings]
        num_recv_nodes = self.exchange_comm_vol(num_send_nodes)
        recv_embeddings = self._exchange_3D_tensors(send_embeddings, num_recv_nodes, send_embeddings[0].size(1), send_embeddings[0].size(2))
        return recv_embeddings
    
    def exchange_embeddings_single_layer(self, send_embeddings: List, size: int = None, async_op: bool = False) -> Tuple[List, Work]:
        if size is None:
            num_send_nodes = [x.size(0) for x in send_embeddings]
            num_recv_nodes = self.exchange_comm_vol(num_send_nodes)
        else:
            num_recv_nodes = [size for _ in range(self.world_size)]
        recv_embeddings, work = self._exchange_2D_tensors_f(send_embeddings, num_recv_nodes, send_embeddings[0].size(1), async_op)
        return recv_embeddings, work
    
    def exchange_comm_vol(self, comm_vol: List) -> List:
        return self.exchange_single_number(comm_vol)

    def barrier(self):
        dist.barrier()

    def all_reduce_data(self, data: torch.Tensor, operation: str = 'sum'):
        if operation == 'sum':
            dist.all_reduce(data, op=dist.ReduceOp.SUM)
        elif operation == 'mean':
            dist.all_reduce(data, op=dist.ReduceOp.SUM)
            data /= self.world_size
        else:
            raise NotImplementedError
        
        return data