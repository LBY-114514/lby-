import os
import torch
import hashlib
import json
import base64
from PIL import Image
import torchvision.transforms as transforms
from model import WatermarkEmbedder


class Config:
    embedder_model_path = "saved_models/embedder_final.pth"
    img_size = 32
    watermark_len = 128  # 保持与模型一致
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dir = "original_images"
    output_dir = "watermarked_images"
    watermark_record_dir = "watermark_records"


def text_to_tensor(text, length=128):
    """将文本转换为固定长度的张量"""
    # 文本编码为Base64
    b64_encoded = base64.b64encode(text.encode('utf-8')).decode('utf-8')
    # 计算哈希值作为种子
    hash_obj = hashlib.sha256(b64_encoded.encode())
    seed = int(hash_obj.hexdigest()[:8], 16)
    
    # 生成与文本关联的二进制张量
    torch.manual_seed(seed)
    tensor = torch.randint(0, 2, (length,), dtype=torch.float32)
    return tensor, b64_encoded  # 返回张量和编码后的文本


def generate_watermark(image_path, account_id):
    """生成包含时间戳和账号信息的文本水印"""
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    watermark_text = f"timestamp:{timestamp};account:{account_id};image_path:{image_path}"
    return watermark_text


def embed_watermark(account_id):
    """嵌入水印，需要传入账号信息"""
    os.makedirs(Config.output_dir, exist_ok=True)
    os.makedirs(Config.watermark_record_dir, exist_ok=True)
    
    embedder = WatermarkEmbedder(
        watermark_len=Config.watermark_len,
        img_size=Config.img_size
    ).to(Config.device)
    embedder.load_state_dict(torch.load(Config.embedder_model_path, map_location=Config.device))
    embedder.eval()
    
    transform = transforms.Compose([
        transforms.Resize((Config.img_size, Config.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    for filename in os.listdir(Config.input_dir):
        if filename.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
            try:
                img_path = os.path.join(Config.input_dir, filename)
                img = Image.open(img_path).convert("RGB")
                img_tensor = transform(img).unsqueeze(0).to(Config.device)
                
                # 生成文本水印（时间戳+账号）
                watermark_text = generate_watermark(img_path, account_id)
                # 转换为张量
                watermark_tensor, b64_encoded = text_to_tensor(watermark_text, Config.watermark_len)
                watermark_tensor = watermark_tensor.unsqueeze(0).to(Config.device)
                
                with torch.no_grad():
                    watermarked_tensor = embedder(img_tensor, watermark_tensor)
                
                # 保存带水印图像
                watermarked_img = watermarked_tensor.squeeze(0).cpu()
                watermarked_img = transforms.Normalize(
                    mean=[-1, -1, -1], std=[2, 2, 2]
                )(watermarked_img)
                watermarked_img = transforms.ToPILImage()(watermarked_img)
                save_path = os.path.join(Config.output_dir, filename)
                watermarked_img.save(save_path)
                
                # 保存原始文本水印（用于验证）
                record_filename = os.path.splitext(filename)[0] + ".json"
                record_path = os.path.join(Config.watermark_record_dir, record_filename)
                with open(record_path, "w") as f:
                    json.dump({
                        "watermark_text": watermark_text,
                        "b64_encoded": b64_encoded
                    }, f)
                
                print(f"成功处理: {filename} → 水印文本: {watermark_text}")
                
            except Exception as e:
                print(f"处理 {filename} 失败: {str(e)}")


if __name__ == "__main__":
    # 示例：传入账号信息（实际使用时替换为真实账号）
    user_account = "lby666"  # 这里替换为实际账号
    embed_watermark(user_account)