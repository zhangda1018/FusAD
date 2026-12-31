"""Forecast model extracted from the supplied FusAD_Forecasting.py and utils.py."""
import torch
import torch.nn as nn
from einops import rearrange
from .ASM import Adaptive_Spectral_Module
from .IFM import IFM


class DropPath(nn.Module):
    """Per-sample stochastic depth with surviving residuals scaled by 1/p."""
    def __init__(self, drop_prob):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        return x * x.new_empty(shape).bernoulli_(keep).div_(keep)


def random_masking_3D(xb, mask_ratio):
    """
    随机掩码3D张量，用于预训练任务
    Args:
        xb: [bs x num_patch x dim] 输入张量
        mask_ratio: 掩码比例
    Returns:
        x_masked: 掩码后的张量
        x_kept: 保留的张量
        mask: 二值掩码
        ids_restore: 恢复索引
    """
    bs, L, D = xb.shape
    x = xb.clone()

    len_keep = int(L * (1 - mask_ratio))
    noise = torch.rand(bs, L, device=xb.device)

    ids_shuffle = torch.argsort(noise, dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)

    ids_keep = ids_shuffle[:, :len_keep]
    x_kept = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

    x_removed = torch.zeros(bs, L - len_keep, D, device=xb.device)
    x_ = torch.cat([x_kept, x_removed], dim=1)

    x_masked = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, D))

    mask = torch.ones([bs, L], device=x.device)
    mask[:, :len_keep] = 0
    mask = torch.gather(mask, dim=1, index=ids_restore)
    
    return x_masked, x_kept, mask, ids_restore


class FusAD_layer(nn.Module):
    """
    FusAD层：结合自适应频谱模块(ASM)和交互融合模块(IFM)
    """
    def __init__(self, dim, mlp_ratio=3., drop=0., drop_path=0., norm_layer=nn.LayerNorm,
                 use_IFM=True, use_ASM=True, adaptive_filter=True):
        super().__init__()
        self.use_IFM = use_IFM
        self.use_ASM = use_ASM
        
        self.norm1 = norm_layer(dim)
        self.asm = Adaptive_Spectral_Module(dim, drop=drop, adaptive_filter=adaptive_filter)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.ifm = IFM(in_features=dim, hidden_features=mlp_hidden_dim, drop=drop)

    def forward(self, x):
        if self.use_IFM and self.use_ASM:
            x = x + self.drop_path(self.ifm(self.norm2(self.asm(self.norm1(x)))))
        elif self.use_IFM:
            x = x + self.drop_path(self.ifm(self.norm2(x)))
        elif self.use_ASM:
            x = x + self.drop_path(self.asm(self.norm1(x)))
        return x


class FusAD(nn.Module):
    """
    FusAD主模型：用于时间序列预测
    """
    def __init__(self, args):
        super(FusAD, self).__init__()
        self.args = args
        self.patch_size = args.patch_size
        self.stride = self.patch_size // 2
        num_patches = int((args.seq_len - self.patch_size) / self.stride + 1)

        # 输入嵌入层
        self.input_layer = nn.Linear(self.patch_size, args.emb_dim)

        # 随机深度衰减规则
        dpr = [x.item() for x in torch.linspace(0, args.dropout, args.depth)]

        # FusAD层堆叠
        self.jafa_blocks = nn.ModuleList([
            FusAD_layer(
                dim=args.emb_dim, 
                drop=args.dropout, 
                drop_path=dpr[i],
                use_IFM=args.IFM,
                use_ASM=args.ASM,
                adaptive_filter=args.adaptive_filter
            )
            for i in range(args.depth)]
        )

        # 输出层
        self.out_layer = nn.Linear(args.emb_dim * num_patches, args.pred_len)

    def pretrain(self, x_in):
        """预训练前向传播（掩码重建）"""
        x = rearrange(x_in, 'b l m -> b m l')
        x_patched = x.unfold(dimension=-1, size=self.patch_size, step=self.stride)
        x_patched = rearrange(x_patched, 'b m n p -> (b m) n p')

        xb_mask, _, self.mask, _ = random_masking_3D(x_patched, mask_ratio=self.args.mask_ratio)
        self.mask = self.mask.bool()
        xb_mask = self.input_layer(xb_mask)

        for jafa_blk in self.jafa_blocks:
            xb_mask = jafa_blk(xb_mask)

        return xb_mask, self.input_layer(x_patched)

    def forward(self, x):
        """正常前向传播（预测）"""
        B, L, M = x.shape

        # 实例归一化
        means = x.mean(1, keepdim=True).detach()
        x = x - means
        stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        x /= stdev

        # Patch嵌入
        x = rearrange(x, 'b l m -> b m l')
        x = x.unfold(dimension=-1, size=self.patch_size, step=self.stride)
        x = rearrange(x, 'b m n p -> (b m) n p')
        x = self.input_layer(x)

        # FusAD层处理
        for jafa_blk in self.jafa_blocks:
            x = jafa_blk(x)

        # 输出映射
        outputs = self.out_layer(x.reshape(B * M, -1))
        outputs = rearrange(outputs, '(b m) l -> b l m', b=B)

        # 反归一化
        outputs = outputs * stdev
        outputs = outputs + means

        return outputs


