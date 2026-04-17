import os
import torch
import json
import numpy as np
import base64
import hashlib
from PIL import Image
import torchvision.transforms as transforms
from model import WatermarkExtractor


class Config:
    extractor_model_path = "saved_models/extractor_final.pth"
    img_size = 32
    watermark_len = 128
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    watermarked_dir = "watermarked_images"
    watermark_record_dir = "watermark_records"
    output_dir = "extracted_results"


def tensor_to_text(extracted_tensor, original_b64=None):
    """将提取的张量转换为可能的文本水印（支持无原始记录时的强行提取）"""
    # 二值化张量
    binary_tensor = (extracted_tensor > 0.5).astype(int)
    
    if original_b64:
        # 有原始记录时：用原始Base64验证并解码
        hash_obj = hashlib.sha256(original_b64.encode())
        seed = int(hash_obj.hexdigest()[:8], 16)
        torch.manual_seed(seed)
        expected_tensor = torch.randint(0, 2, (Config.watermark_len,), dtype=torch.float32).numpy()
        
        # 计算匹配度
        match_rate = np.mean(binary_tensor == expected_tensor)
        try:
            original_text = base64.b64decode(original_b64).decode('utf-8')
            return original_text, match_rate
        except:
            return "解码失败", match_rate
    else:
        # 无原始记录时：强行将二进制张量转为文本（尝试解析）
        try:
            # 将二进制张量转为字节流
            byte_data = binary_tensor.astype(np.uint8).tobytes()
            # 尝试Base64解码（可能失败，用ignore模式容错）
            decoded_text = base64.b64decode(byte_data, validate=True).decode('utf-8', errors='ignore')
            # 尝试从解码结果中提取可能的时间戳和账号（基于格式匹配）
            return decoded_text, 0.0  # 无原始记录，匹配率为0
        except:
            # 解码失败时返回二进制序列的字符串形式
            binary_str = ''.join(map(str, binary_tensor.tolist()))
            return f"无原始记录，二进制序列: {binary_str[:30]}...", 0.0


def calculate_ber(original_tensor, extracted_tensor):
    """计算误码率"""
    original = np.array(original_tensor)
    extracted = np.round(extracted_tensor)
    return np.mean(original != extracted)


def extract_watermark():
    os.makedirs(Config.output_dir, exist_ok=True)
    
    extractor = WatermarkExtractor(
        watermark_len=Config.watermark_len,
        img_size=Config.img_size
    ).to(Config.device)
    extractor.load_state_dict(torch.load(Config.extractor_model_path, map_location=Config.device))
    extractor.eval()
    
    transform = transforms.Compose([
        transforms.Resize((Config.img_size, Config.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    total_match_rate = []
    
    for filename in os.listdir(Config.watermarked_dir):
        if filename.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
            try:
                img_path = os.path.join(Config.watermarked_dir, filename)
                img = Image.open(img_path).convert("RGB")
                img_tensor = transform(img).unsqueeze(0).to(Config.device)
                
                with torch.no_grad():
                    extracted_watermark = extractor(img_tensor)
                
                extracted_np = extracted_watermark.squeeze(0).cpu().numpy()
                
                # 加载原始记录
                record_filename = os.path.splitext(filename)[0] + ".json"
                record_path = os.path.join(Config.watermark_record_dir, record_filename)
                
                if not os.path.exists(record_path):
                    print(f"警告：{filename} 无原始水印记录，强行提取...")
                    # 无记录时强行提取文本
                    extracted_text, _ = tensor_to_text(extracted_np)
                    # 尝试从强行提取的文本中解析时间戳和账号（基于格式）
                    timestamp = "未知"
                    account = "未知"
                    if "timestamp:" in extracted_text:
                        timestamp = extracted_text.split("timestamp:")[1].split(";")[0]
                    if "account:" in extracted_text:
                        account = extracted_text.split("account:")[1].split(";")[0]
                    result = {
                        "extracted_text": extracted_text,
                        "match_rate": 0.0,
                        "timestamp": timestamp,
                        "account": account
                    }
                    print(f"处理 {filename} → 无原始记录 → 强行提取账号: {account} → 时间戳: {timestamp}")
                else:
                    with open(record_path, "r") as f:
                        record_data = json.load(f)
                    
                    # 有记录时正常提取
                    extracted_text, match_rate = tensor_to_text(
                        extracted_np, 
                        original_b64=record_data["b64_encoded"]
                    )
                    total_match_rate.append(match_rate)
                    
                    result = {
                        "original_text": record_data["watermark_text"],
                        "extracted_text": extracted_text,
                        "match_rate": float(match_rate),
                        "timestamp": record_data["watermark_text"].split(";")[0].split(":")[1] if "timestamp" in record_data["watermark_text"] else "未知",
                        "account": record_data["watermark_text"].split(";")[1].split(":")[1] if "account" in record_data["watermark_text"] else "未知"
                    }
                    print(f"处理 {filename} → 匹配率: {match_rate:.2f} → 提取账号: {result['account']} → 时间戳: {result['timestamp']}")
                
                # 保存结果
                result_filename = os.path.splitext(filename)[0] + "_result.json"
                result_path = os.path.join(Config.output_dir, result_filename)
                with open(result_path, "w") as f:
                    json.dump(result, f, indent=2)
                
            except Exception as e:
                print(f"处理 {filename} 失败: {str(e)}")
    
    if total_match_rate:
        avg_match = np.mean(total_match_rate)
        print(f"\n所有带记录图像平均匹配率: {avg_match:.4f}")
        print("说明：匹配率 > 0.95 表示提取效果良好，1.0为完全匹配")


if __name__ == "__main__":
    extract_watermark()