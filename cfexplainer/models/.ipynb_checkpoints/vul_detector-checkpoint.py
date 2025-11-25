import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Linear, ReLU, Dropout, Parameter

from torch_geometric.nn import (
    GCNConv, GatedGraphConv, GINConv, GraphConv, 
    GATConv, GATv2Conv, GlobalAttention, TopKPooling, SAGPooling,
    global_add_pool, global_mean_pool, global_max_pool
)
from torch_geometric.utils import *

# 完整的 torch_scatter 兼容性修复
try:
    import torch_scatter
    from torch_scatter import scatter_softmax, scatter_add
    print("Using torch_scatter with direct imports")
except ImportError:
    try:
        import torch_scatter
        from torch_scatter.scatter import scatter_softmax, scatter_add
        print("Using torch_scatter.scatter imports")
    except ImportError:
        print("Using compatibility wrappers for scatter functions")
        import torch
        
        def scatter_add(src, index, dim=0, dim_size=None):
            if dim_size is None:
                dim_size = index.max().item() + 1
            size = list(src.size())
            size[dim] = dim_size
            out = torch.zeros(size, dtype=src.dtype, device=src.device)
            return out.index_add_(dim, index, src)
        
        def scatter_softmax(src, index, dim=0, eps=1e-12):
            max_value = scatter_max(src, index, dim=dim)[0]
            max_value = max_value.index_select(dim, index)
            exp_src = torch.exp(src - max_value)
            sum_exp = scatter_add(exp_src, index, dim=dim)
            sum_exp = sum_exp.index_select(dim, index)
            return exp_src / (sum_exp + eps)
        
        def scatter_max(src, index, dim=0, dim_size=None):
            if dim_size is None:
                dim_size = index.max().item() + 1
            size = list(src.size())
            size[dim] = dim_size
            out = torch.full(size, float('-inf'), dtype=src.dtype, device=src.device)
            out_max = out.scatter_reduce_(dim, index, src, reduce='amax')
            return out_max, None

globals()['scatter_add'] = scatter_add
globals()['scatter_softmax'] = scatter_softmax

class GNNPool(nn.Module):
    def __init__(self):
        super().__init__()

class GlobalMeanPool(GNNPool):
    def __init__(self):
        super().__init__()

    def forward(self, x, batch):
        return global_mean_pool(x, batch)

class GlobalAddPool(GNNPool):
    def __init__(self):
        super().__init__()

    def forward(self, x, batch):
        return global_add_pool(x, batch)
    
class GlobalMaxPool(GNNPool):
    def __init__(self):
        super().__init__()

    def forward(self, x, batch):
        return global_max_pool(x, batch)

class EdgeFeatureProcessor(nn.Module):
    """边特征处理器"""
    def __init__(self, edge_dim, hidden_dim):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            Linear(edge_dim, hidden_dim),
            nn.ReLU(),
            Linear(hidden_dim, hidden_dim),
            nn.Tanh()
        )
        
    def forward(self, edge_attr):
        return self.edge_mlp(edge_attr)

class HierarchicalPooling(nn.Module):
    """层次化图池化模块"""
    def __init__(self, hidden_dim, ratio=0.8, pool_type='topk'):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.ratio = ratio
        
        if pool_type == 'topk':
            self.pool = TopKPooling(hidden_dim, ratio=ratio)
        elif pool_type == 'sag':
            self.pool = SAGPooling(hidden_dim, ratio=ratio)
        else:
            raise ValueError(f"Unsupported pool type: {pool_type}")
            
        self.fusion = nn.Sequential(
            Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            Dropout(0.1)
        )
        
    def forward(self, x, edge_index, edge_attr=None, batch=None):
        x1, edge_index1, edge_attr1, batch1, _, _ = self.pool(
            x, edge_index, edge_attr, batch
        )
        
        x2, edge_index2, edge_attr2, batch2, _, _ = self.pool(
            x1, edge_index1, edge_attr1, batch1
        )
        
        if batch is not None:
            global_x = global_mean_pool(x, batch)
            global_x1 = global_mean_pool(x1, batch1)
            global_x2 = global_mean_pool(x2, batch2)
        else:
            global_x = x.mean(dim=0, keepdim=True)
            global_x1 = x1.mean(dim=0, keepdim=True)
            global_x2 = x2.mean(dim=0, keepdim=True)
        
        multiscale_features = torch.cat([global_x, global_x1, global_x2], dim=1)
        fused_output = self.fusion(multiscale_features)
        
        return fused_output

class EnhancedDetector(nn.Module):
    def __init__(self, args, **kwargs):
        super(EnhancedDetector, self).__init__()
        self.args = args
        
        # 边特征处理器
        if args.use_edge_features:
            self.edge_processor = EdgeFeatureProcessor(args.edge_attr_dim, args.gnn_hidden_size)
        
        # 初始线性变换
        self.linear = nn.Sequential(
            Linear(args.gnn_feature_dim_size, args.gnn_hidden_size),
            nn.ReLU(),
            nn.Dropout(args.dropout_rate),
        )

        # GNN层 - 完全重写GATv2逻辑
        self.gnn_layers = torch.nn.ModuleList()
        for i in range(args.num_gnn_layers):
            if args.gnn_model == "GCNConv":
                gnn_layer = GCNConv(args.gnn_hidden_size, args.gnn_hidden_size)
            elif args.gnn_model == "GAT" or args.gnn_model == "GATv2":
                # 简化GATv2配置，确保维度匹配
                gnn_layer = GATv2Conv(
                    args.gnn_hidden_size,  # 输入维度
                    args.gnn_hidden_size,  # 输出维度 - 直接使用隐藏层大小
                    heads=1,  # 暂时使用单头，避免维度问题
                    concat=False,  # 不拼接，直接输出隐藏层大小
                    dropout=args.dropout_rate,
                    edge_dim=args.edge_attr_dim if args.use_edge_features else None,
                    add_self_loops=True
                )
                print(f"GATv2 layer {i}: input_dim={args.gnn_hidden_size}, output_dim={args.gnn_hidden_size}")
            elif args.gnn_model == "GatedGraphConv":
                gnn_layer = GatedGraphConv(args.gnn_hidden_size, args.num_ggnn_steps)
            elif args.gnn_model == "GINConv":
                gnn_layer = GINConv(
                    nn.Sequential(
                        Linear(args.gnn_hidden_size, args.gnn_hidden_size),
                        ReLU(),
                        Linear(args.gnn_hidden_size, args.gnn_hidden_size)
                    ),
                    train_eps=args.gin_train_eps
                )
            elif args.gnn_model == "GraphConv":
                gnn_layer = GraphConv(args.gnn_hidden_size, args.gnn_hidden_size)
            else:
                raise ValueError(f"Unsupported GNN model: {args.gnn_model}")

            self.gnn_layers.append(gnn_layer)
        
        # 移除复杂的维度调整层
        self.gat_dim_adjust = nn.Identity()
        
        self.relu = ReLU()
        self.dropout = Dropout(args.dropout_rate)
        
        # 残差连接的层索引
        self.relu_layers_index = list(range(args.num_gnn_layers))
        self.dropout_layers_index = list(range(args.num_gnn_layers))
        
        # 层次化池化
        if args.use_hierarchical_pooling:
            self.hierarchical_pool = HierarchicalPooling(
                args.gnn_hidden_size, 
                ratio=args.pool_ratio
            )
        else:
            # 全局池化
            if args.graph_pooling == "mean":
                self.pool = GlobalMeanPool()
            elif args.graph_pooling == "max":
                self.pool = GlobalMaxPool()
            elif args.graph_pooling == "add":
                self.pool = GlobalAddPool()
            else:
                self.pool = GlobalMeanPool()

        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(args.gnn_hidden_size, args.gnn_hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(args.dropout_rate),
            nn.Linear(args.gnn_hidden_size // 2, args.num_classes)
        )

    def forward(self, x, edge_index, batch=None, edge_attr=None, **kwargs):
        # 处理边特征
        processed_edge_attr = None
        if self.args.use_edge_features and edge_attr is not None:
            processed_edge_attr = self.edge_processor(edge_attr)
        
        output = self.linear(x)
        
        # 统一处理所有GNN层的前向传播
        for gnn_layer in self.gnn_layers:
            layer_input = output
            
            # 根据GNN层类型传递不同的参数
            if self.args.gnn_model in ["GAT", "GATv2"] and self.args.use_edge_features:
                output = gnn_layer(layer_input, edge_index, edge_attr=processed_edge_attr)
            elif self.args.gnn_model in ["GAT", "GATv2"]:
                output = gnn_layer(layer_input, edge_index)
            else:
                output = gnn_layer(layer_input, edge_index)
            
            # 应用维度调整（通常为恒等映射）
            output = self.gat_dim_adjust(output)
            
            # 残差连接
            if self.args.residual and layer_input.size() == output.size():
                output = output + layer_input
            
            output = self.relu(output)
            output = self.dropout(output)
        
        # 池化
        if self.args.use_hierarchical_pooling:
            pooled_output = self.hierarchical_pool(output, edge_index, processed_edge_attr, batch)
        else:
            pooled_output = self.pool(output, batch)
        
        logits = self.classifier(pooled_output)
        
        return logits
    
    def get_emb(self, x, edge_index, batch=None, edge_attr=None, **kwargs):
        """获取图嵌入（用于解释器等）"""
        processed_edge_attr = None
        if self.args.use_edge_features and edge_attr is not None:
            processed_edge_attr = self.edge_processor(edge_attr)
        
        output = self.linear(x)
        
        for gnn_layer_index, gnn_layer in enumerate(self.gnn_layers):
            layer_input = output
            
            if self.args.gnn_model in ["GAT", "GATv2"] and self.args.use_edge_features:
                layer_output = gnn_layer(layer_input, edge_index, edge_attr=processed_edge_attr)
            elif self.args.gnn_model in ["GAT", "GATv2"]:
                layer_output = gnn_layer(layer_input, edge_index)
            else:
                layer_output = gnn_layer(layer_input, edge_index)
            
            layer_output = self.gat_dim_adjust(layer_output)
            
            if self.args.residual and layer_input.size() == layer_output.size():
                output = layer_output + layer_input
            else:
                output = layer_output
                
            if gnn_layer_index in self.relu_layers_index:
                output = self.relu(output)
            if gnn_layer_index in self.dropout_layers_index:
                output = self.dropout(output)

        if batch is not None:
            output = self.pool(output, batch)
        
        return output

def model_diagnosis(model, sample_batch, device):
    """检查模型前向传播是否正常"""
    model.eval()
    with torch.no_grad():
        try:
            x, edge_index, batch = sample_batch.x, sample_batch.edge_index, sample_batch.batch
            edge_attr = getattr(sample_batch, 'edge_attr', None)
            
            print(f"Input shapes: x={x.shape}, edge_index={edge_index.shape}, batch={batch.shape if batch is not None else 'None'}")
            
            if edge_attr is not None:
                print(f"Edge attr shape: {edge_attr.shape}")
                output = model(x.to(device), edge_index.to(device), batch.to(device), edge_attr=edge_attr.to(device))
            else:
                output = model(x.to(device), edge_index.to(device), batch.to(device))
                
            print(f"Model output shape: {output.shape}")
            print(f"Output range: [{output.min().item():.4f}, {output.max().item():.4f}]")
            print(f"Output mean: {output.mean().item():.4f}")
            return True
        except Exception as e:
            print(f"Model forward failed: {e}")
            import traceback
            traceback.print_exc()
            return False

# 使用示例和参数配置
class EnhancedArgs:
    def __init__(self):
        # 基础参数
        self.gnn_feature_dim_size = 128
        self.gnn_hidden_size = 256
        self.dropout_rate = 0.3
        self.num_gnn_layers = 3
        self.residual = True
        self.num_classes = 2
        
        # 图注意力参数
        self.gnn_model = "GCNConv"
        self.num_heads = 4
        
        # 边特征参数
        self.use_edge_features = False
        self.edge_attr_dim = 64
        
        # 层次化池化参数
        self.use_hierarchical_pooling = False
        self.pool_ratio = 0.8
        self.hierarchical_pool_type = "topk"
        
        # 全局池化
        self.graph_pooling = "mean"
        
        # GIN参数
        self.gin_train_eps = False
        
        # GGNN参数
        self.num_ggnn_steps = 3

if __name__ == "__main__":
    args = EnhancedArgs()
    model = EnhancedDetector(args)
    
    print("增强的漏洞检测模型结构:")
    print(f"- GNN模型: {args.gnn_model}")
    print(f"- 支持边特征: {args.use_edge_features}")
    print(f"- 层次化池化: {args.use_hierarchical_pooling}")
    print(f"- 残差连接: {args.residual}")
    print(f"- 隐藏层维度: {args.gnn_hidden_size}")
    print(f"- GNN层数: {args.num_gnn_layers}")