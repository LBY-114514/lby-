from flask import Flask, render_template, jsonify
import subprocess
import os
import json
import glob

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
def get_python_path():
    path_file = os.path.join(BASE_DIR, "python_path.txt")
    try:
        with open(path_file, "r", encoding="utf-8") as f:
            path = f.readline().strip()
        return path
    except:
        # 如果找不到文件，给个默认提示
        return "python"
PYTHON_PATH = get_python_path()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/embed')
def embed():
    try:
        subprocess.run([
            PYTHON_PATH,
            os.path.join(BASE_DIR, "embed_watermark.py")
        ], check=True, capture_output=True, text=True, encoding="utf-8")
        return jsonify({"status": "success"})
    except Exception as e:
        return jsonify({"status": "error", "msg": str(e)})

@app.route('/extract')
def extract():
    try:
        subprocess.run([
            PYTHON_PATH,
            os.path.join(BASE_DIR, "extract_watermark.py")
        ], check=True, capture_output=True, text=True, encoding="utf-8")
        return jsonify({"status": "success"})
    except Exception as e:
        return jsonify({"status": "error", "msg": str(e)})

@app.route('/get_account')
def get_account():
    try:
        records = glob.glob("watermark_records/*.json")
        if not records:
            return jsonify({"account": "未生成水印"})
        latest = max(records, key=os.path.getctime)
        with open(latest, "r", encoding="utf-8") as f:
            data = json.load(f)
        text = data.get("watermark_text", "")
        if "account:" in text:
            account = text.split("account:")[1].split(";")[0].strip()
            return jsonify({"account": account})
        return jsonify({"account": "未知"})
    except:
        return jsonify({"account": "读取失败"})

@app.route('/ipfs')
def ipfs():
    try:
        subprocess.run([
            PYTHON_PATH,
            os.path.join(BASE_DIR, "ipfs_upload.py")
        ], check=True)

        with open("ipfs_cid_result.json", "r", encoding="utf-8") as f:
            data = json.load(f)

        return jsonify({
            "status": "success",
            "originals": data.get("originals", {}),
            "images": data.get("images", {}),
            "records": data.get("records", {})
        })
    except Exception as e:
        return jsonify({"status": "error", "msg": str(e)})

if __name__ == '__main__':
    app.run(debug=True)