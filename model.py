import torch
import torch.nn as nn
import torch.nn.functional as F


class MA_FFM(nn.Module):
    """多尺度注意力特征融合模块（修复通道不匹配问题）"""
    def __init__(self, in_channels):
        super().__init__()
        # 局部路径：深度可分离卷积
        self.local_conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.local_dw3 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels)
        self.local_dw5 = nn.Conv2d(in_channels, in_channels, kernel_size=5, padding=2, groups=in_channels)
        self.local_conv2 = nn.Conv2d(2*in_channels, in_channels, kernel_size=1)
        
        # 全局路径：修正卷积层输出通道，确保与BN层匹配
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        # 关键修复：全局路径中间通道数设为in_channels//2，最终输出in_channels
        self.global_conv1 = nn.Conv2d(in_channels, in_channels//2, kernel_size=1)
        self.global_conv2 = nn.Conv2d(in_channels//2, in_channels, kernel_size=1)
        
        # 激活与归一化（BN层通道数与输入保持一致）
        self.relu = nn.ReLU()
        self.bn_local1 = nn.BatchNorm2d(in_channels)
        self.bn_dw3 = nn.BatchNorm2d(in_channels)
        self.bn_dw5 = nn.BatchNorm2d(in_channels)
        self.bn_local2 = nn.BatchNorm2d(in_channels)
        self.bn_global1 = nn.BatchNorm2d(in_channels//2)  # 与global_conv1输出匹配
        self.bn_global2 = nn.BatchNorm2d(in_channels)     # 与global_conv2输出匹配

    def forward(self, x):
        # 局部路径计算
        x_local = self.relu(self.bn_local1(self.local_conv1(x)))
        x_dw3 = self.relu(self.bn_dw3(self.local_dw3(x_local)))
        x_dw5 = self.relu(self.bn_dw5(self.local_dw5(x_local)))
        x_local_cat = torch.cat([x_dw3, x_dw5], dim=1)
        x_local_out = self.relu(self.bn_local2(self.local_conv2(x_local_cat)))
        
        # 全局路径计算
        x_global = self.global_avgpool(x)
        x_global = self.relu(self.bn_global1(self.global_conv1(x_global)))  # 修复此处BN通道匹配
        x_global_out = self.relu(self.bn_global2(self.global_conv2(x_global)))
        
        # 特征融合
        fusion_gate = torch.sigmoid(x_local_out + x_global_out)
        x_out = x * fusion_gate
        return x_out


class SE_Block(nn.Module):
    """Squeeze-Excitation注意力块"""
    def __init__(self, in_channels, reduction=4):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(in_channels, in_channels//reduction),
            nn.ReLU(),
            nn.Linear(in_channels//reduction, in_channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        batch_size, channels, _, _ = x.size()
        x_sq = self.squeeze(x).view(batch_size, channels)
        x_ex = self.excitation(x_sq).view(batch_size, channels, 1, 1)
        return x * x_ex


class CNN_Branch(nn.Module):
    """CNN分支：提取局部特征"""
    def __init__(self, in_channels=3, out_channels=64):
        super().__init__()
        self.cnn_layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels//2, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels//2),
            nn.ReLU(),
            SE_Block(out_channels//2),
            
            nn.Conv2d(out_channels//2, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            SE_Block(out_channels),
            
            MA_FFM(out_channels)  # 确保输入通道与MA_FFM一致
        )

    def forward(self, x):
        return self.cnn_layers(x)


class PatchEmbed(nn.Module):
    """图像分块与嵌入"""
    def __init__(self, img_size=32, patch_size=4, in_channels=3, embed_dim=64):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        batch_size, _, h, w = x.size()
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x


class SwinTransformer_Block(nn.Module):
    """Swin Transformer块"""
    def __init__(self, embed_dim=64, num_heads=4, window_size=4, shift_size=2):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.w_msa = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, 4*embed_dim),
            nn.ReLU(),
            nn.Linear(4*embed_dim, embed_dim)
        )

    def forward(self, x, H, W):
        batch_size, N, _ = x.size()
        shortcut = x
        
        x = self.norm1(x)
        x = x.view(batch_size, H, W, -1).permute(0, 3, 1, 2)
        
        if self.shift_size > 0:
            x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(2, 3))
        
        x = x.view(batch_size, self.embed_dim, H//self.window_size, self.window_size, W//self.window_size, self.window_size)
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
        x = x.view(-1, self.embed_dim, self.window_size**2)
        x = x.transpose(1, 2)
        
        attn_output, _ = self.w_msa(x, x, x)
        
        attn_output = attn_output.transpose(1, 2).view(-1, self.embed_dim, self.window_size, self.window_size)
        attn_output = attn_output.view(batch_size, H//self.window_size, W//self.window_size, self.embed_dim, self.window_size, self.window_size)
        attn_output = attn_output.permute(0, 3, 1, 4, 2, 5).contiguous()
        attn_output = attn_output.view(batch_size, self.embed_dim, H, W)
        
        if self.shift_size > 0:
            attn_output = torch.roll(attn_output, shifts=(self.shift_size, self.shift_size), dims=(2, 3))
        
        attn_output = attn_output.flatten(2).transpose(1, 2)
        x = shortcut + attn_output
        
        shortcut = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = shortcut + x
        
        return x


class Transformer_Branch(nn.Module):
    """Transformer分支：提取全局特征"""
    def __init__(self, in_channels=3, embed_dim=64, img_size=32, patch_size=4):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.patch_dim = img_size // patch_size
        
        self.patch_embed = PatchEmbed(img_size, patch_size, in_channels, embed_dim)
        self.swin_block1 = SwinTransformer_Block(embed_dim, num_heads=4, window_size=4, shift_size=0)
        self.swin_block2 = SwinTransformer_Block(embed_dim, num_heads=4, window_size=4, shift_size=2)
        
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, embed_dim, kernel_size=patch_size, stride=patch_size),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU()
        )

    def forward(self, x):
        x_patch = self.patch_embed(x)
        x_swin1 = self.swin_block1(x_patch, self.patch_dim, self.patch_dim)
        x_swin2 = self.swin_block2(x_swin1, self.patch_dim, self.patch_dim)
        
        x_swin = x_swin2.transpose(1, 2).view(-1, 64, self.patch_dim, self.patch_dim)
        x_out = self.upsample(x_swin)
        return x_out


class WatermarkEmbedder(nn.Module):
    """水印嵌入器：CNN+Transformer混合架构"""
    def __init__(self, watermark_len=128, img_size=32, in_channels=3):
        super().__init__()
        self.watermark_len = watermark_len
        self.img_size = img_size
        
        # 水印处理
        self.watermark_proj = nn.Sequential(
            nn.Linear(watermark_len, 3 * img_size * img_size),
            nn.ReLU(),
            nn.Unflatten(1, (3, img_size, img_size))
        )
        
        # 多分支特征提取
        self.cnn_branch = CNN_Branch(in_channels=3, out_channels=64)
        self.transformer_branch = Transformer_Branch(in_channels=3, embed_dim=64, img_size=img_size)
        self.identity_branch = nn.Conv2d(3, 64, kernel_size=1)
        
        # 分支特征融合
        self.fusion_conv = nn.Conv2d(3*64, 64, kernel_size=1)
        self.fusion_maffm = MA_FFM(64)
        
        # 图像恢复
        self.recover_conv = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 3, kernel_size=3, padding=1),
            nn.Tanh()
        )

    def forward(self, aigc_content, watermark):
        # 水印处理：转为图像维度
        watermark_tensor = self.watermark_proj(watermark)
        
        # 水印与原始内容初步融合
        content_with_wm = aigc_content + 0.1 * watermark_tensor  # 控制水印强度
        
        # 多分支特征提取
        cnn_feat = self.cnn_branch(content_with_wm)
        transformer_feat = self.transformer_branch(content_with_wm)
        identity_feat = self.identity_branch(aigc_content)
        
        # 特征融合
        fused_feat = torch.cat([cnn_feat, transformer_feat, identity_feat], dim=1)
        fused_feat = self.fusion_conv(fused_feat)
        fused_feat = self.fusion_maffm(fused_feat)
        
        # 生成带水印的内容
        watermarked_content = self.recover_conv(fused_feat)
        
        # 残差连接：确保输出接近原始内容（水印不可见性）
        watermarked_content = aigc_content + 0.1 * watermarked_content
        return torch.clamp(watermarked_content, -1.0, 1.0)


class WatermarkExtractor(nn.Module):
    """水印提取器：从带水印的图像中提取水印信息"""
    def __init__(self, watermark_len=128, img_size=32, in_channels=3):
        super().__init__()
        self.watermark_len = watermark_len
        
        # 复用现有分支结构进行特征提取
        self.cnn_branch = CNN_Branch(in_channels=in_channels, out_channels=64)
        self.transformer_branch = Transformer_Branch(in_channels=in_channels, embed_dim=64, img_size=img_size)
        
        # 特征融合
        self.fusion_conv = nn.Conv2d(64 + 64, 128, kernel_size=1)
        self.fusion_se = SE_Block(128)
        
        # 深层特征提取
        self.deep_features = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1, stride=2),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            SE_Block(256),
            
            nn.Conv2d(256, 512, kernel_size=3, padding=1, stride=2),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            SE_Block(512)
        )
        
        # 全局平均池化
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        
        # 水印提取头
        self.fc = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, watermark_len),
            nn.Tanh()  # 输出与水印相同范围
        )

    def forward(self, watermarked_content):
        # 多分支特征提取
        cnn_feat = self.cnn_branch(watermarked_content)
        transformer_feat = self.transformer_branch(watermarked_content)
        
        # 特征融合
        fused_feat = torch.cat([cnn_feat, transformer_feat], dim=1)
        fused_feat = self.fusion_conv(fused_feat)
        fused_feat = self.fusion_se(fused_feat)
        
        # 深层特征提取
        deep_feat = self.deep_features(fused_feat)
        
        # 全局特征与水印提取
        global_feat = self.global_avgpool(deep_feat).flatten(1)
        extracted_watermark = self.fc(global_feat)
        
        return extracted_watermark