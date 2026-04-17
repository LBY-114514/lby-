import requests
import json
import os

# IPFS 本地节点地址
IPFS_API = "http://127.0.0.1:5001/api/v0"

def upload_file_to_ipfs(file_path):
    """
    上传单个文件到 IPFS
    返回：CID (哈希值)
    """
    if not os.path.exists(file_path):
        print(f"❌ 文件不存在：{file_path}")
        return None

    try:
        # 上传文件
        with open(file_path, "rb") as f:
            res = requests.post(f"{IPFS_API}/add", files={"file": f})

        if res.status_code == 200:
            cid = res.json()["Hash"]
            print(f"✅ 上传成功！")
            print(f"📄 文件名：{os.path.basename(file_path)}")
            print(f"🔑 IPFS CID：{cid}")
            print("---------------------------------------")
            return cid
        else:
            print("❌ 上传失败")
            return None

    except Exception as e:
        print(f"❌ 连接 IPFS 失败：{e}")
        return None

def upload_watermark_folder(origin_dir, image_dir, json_dir):
    """
    批量上传：原始图片 + 水印图片 + 水印JSON记录
    最终输出一个 CID 清单，用于上区块链
    """
    result = {
        "originals": {},  # 新增：原始图片CID
        "images": {},     # 带水印图片CID
        "records": {}     # 水印记录JSON CID
    }

    print("\n==== 开始上传原始图片 ====\n")
    for img in os.listdir(origin_dir):
        if img.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
            path = os.path.join(origin_dir, img)
            cid = upload_file_to_ipfs(path)
            if cid:
                result["originals"][img] = cid

    print("\n==== 开始上传水印图片 ====\n")
    for img in os.listdir(image_dir):
        if img.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
            path = os.path.join(image_dir, img)
            cid = upload_file_to_ipfs(path)
            if cid:
                result["images"][img] = cid

    print("\n==== 开始上传水印记录JSON ====\n")
    for f in os.listdir(json_dir):
        if f.endswith(".json"):
            path = os.path.join(json_dir, f)
            cid = upload_file_to_ipfs(path)
            if cid:
                result["records"][f] = cid

    # 保存完整的 CID 清单（包含原始图片）
    with open("ipfs_cid_result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4, ensure_ascii=False)

    print("\n✅ 全部上传完成！CID 已保存到 ipfs_cid_result.json")
    print("🔥 这个文件里的 CID 直接上区块链存证即可！")
    return result

# ==================== 配置修改 ====================
# 原始图片文件夹（对应 embed_watermark.py 中的 Config.input_dir）
ORIGINAL_IMAGES = "original_images"

# 水印图片文件夹
WATERMARKED_IMAGES = "watermarked_images"

# 水印JSON记录文件夹
WATERMARK_RECORDS = "watermark_records"
# =================================================

if __name__ == "__main__":
    # 批量上传（新增原始图片目录参数）
    upload_watermark_folder(ORIGINAL_IMAGES, WATERMARKED_IMAGES, WATERMARK_RECORDS)