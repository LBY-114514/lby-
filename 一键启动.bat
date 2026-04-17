@echo off
chcp 65001 >nul
title AIGC版权溯源-一体化工具箱
setlocal enabledelayedexpansion

color 0A

:MAIN_MENU
cls
echo ======================================
echo      AIGC版权溯源系统 - 一体化工具箱
echo ======================================
echo.
echo   [1] 配置Python路径
echo   [2] 检测环境并安装依赖
echo   [3] 嵌入水印
echo   [4] 提取水印
echo   [5] 启动Web界面（推荐）
echo   [6] 退出
echo.
echo ======================================

REM 读取保存的Python路径
set PYTHON_CONFIG=python_path.txt
set PYTHON_CMD=
if exist "%PYTHON_CONFIG%" (
    set /p PYTHON_CMD=<"%PYTHON_CONFIG%"
)

if defined PYTHON_CMD (
    echo ✅ 当前Python路径: %PYTHON_CMD%
) else (
    echo ⚠️  未配置Python路径，请先执行 [1]
)
echo.

set /p choice="请选择功能 (1-6): "

if "%choice%"=="1" goto CONFIG_PYTHON
if "%choice%"=="2" goto CHECK_ENV
if "%choice%"=="3" goto EMBED
if "%choice%"=="4" goto EXTRACT
if "%choice%"=="5" goto WEB
if "%choice%"=="6" goto EXIT

echo ❌ 无效选择，请重新输入
timeout /t 2 >nul
goto MAIN_MENU

:CONFIG_PYTHON
cls
echo ======================================
echo          配置Python路径
echo ======================================
echo.
echo 常见Python路径示例：
echo   ┌─────────────────────────────────────────┐
echo   │ 系统Python（已加入PATH）: python        │
echo   │ Conda环境: D:\conda\envs\pytorch\python.exe │
echo   │ 虚拟环境: C:\venv\Scripts\python.exe    │
echo   │ 手动安装: C:\Python39\python.exe        │
echo   └─────────────────────────────────────────┘
echo.
echo 💡 提示：如果不确定路径，打开cmd输入 "where python" 查看
echo 💡 如果使用Anaconda，建议在Anaconda 中查看路径
echo.
set /p PYTHON_CMD="请输入Python路径: "

if "%PYTHON_CMD%"=="" (
    echo ❌ 路径不能为空
    timeout /t 2 >nul
    goto CONFIG_PYTHON
)

REM 验证路径有效性
"%PYTHON_CMD%" --version >nul 2>nul
if errorlevel 1 (
    echo.
    echo ❌ Python路径无效！请检查路径是否正确
    echo.
    echo 常见问题：
    echo   - 路径中不要有多余的空格
    echo   - 如果路径包含空格，请用双引号括起来
    echo   - 确认该路径下确实有 python.exe
    echo.
    pause
    goto CONFIG_PYTHON
)

echo %PYTHON_CMD% > "%PYTHON_CONFIG%"
echo.
echo ✅ Python路径已保存！
"%PYTHON_CMD%" --version
echo.
pause
goto MAIN_MENU

:CHECK_ENV
cls
echo ======================================
echo          环境检测与依赖安装
echo ======================================
echo.

if not defined PYTHON_CMD (
    echo ❌ 请先配置Python路径！按任意键进入配置...
    pause >nul
    goto CONFIG_PYTHON
)

echo [1/5] 验证Python环境...
"%PYTHON_CMD%" --version
if errorlevel 1 (
    echo ❌ Python环境无效，请重新配置路径
    pause
    goto CONFIG_PYTHON
)
echo ✅ Python环境正常
echo.

echo [2/5] 检查pip...
"%PYTHON_CMD%" -m pip --version >nul 2>nul
if errorlevel 1 (
    echo ❌ pip未安装，正在尝试安装...
    "%PYTHON_CMD%" -m ensurepip
) else (
    echo ✅ pip已就绪
)
echo.

echo [3/5] 检测并安装依赖...
echo.

REM 检查torch
"%PYTHON_CMD%" -c "import torch" 2>nul
if errorlevel 1 (
    echo ⚠️  torch 未安装，正在安装...
    echo 这可能需要几分钟，请耐心等待...
    "%PYTHON_CMD%" -m pip install torch -i https://pypi.tuna.tsinghua.edu.cn/simple
    if errorlevel 1 (
        echo ❌ torch安装失败，尝试官方源...
        "%PYTHON_CMD%" -m pip install torch
    )
    echo ✅ torch安装完成
) else (
    "%PYTHON_CMD%" -c "import torch; print('✅ torch 已安装，版本:', torch.__version__)"
)
echo.

REM 检查torchvision
"%PYTHON_CMD%" -c "import torchvision" 2>nul
if errorlevel 1 (
    echo ⚠️  torchvision 未安装，正在安装...
    "%PYTHON_CMD%" -m pip install torchvision -i https://pypi.tuna.tsinghua.edu.cn/simple
    echo ✅ torchvision 安装完成
) else (
    echo ✅ torchvision 已安装
)
echo.

REM 检查Pillow
"%PYTHON_CMD%" -c "from PIL import Image" 2>nul
if errorlevel 1 (
    echo ⚠️  Pillow 未安装，正在安装...
    "%PYTHON_CMD%" -m pip install Pillow -i https://pypi.tuna.tsinghua.edu.cn/simple
    echo ✅ Pillow安装完成
) else (
    echo ✅ Pillow 已安装
)
echo.

REM 检查numpy
"%PYTHON_CMD%" -c "import numpy" 2>nul
if errorlevel 1 (
    echo ⚠️  numpy 未安装，正在安装...
    "%PYTHON_CMD%" -m pip install numpy -i https://pypi.tuna.tsinghua.edu.cn/simple
    echo ✅ numpy安装完成
) else (
    echo ✅ numpy 已安装
)
echo.

REM 检查flask
"%PYTHON_CMD%" -c "import flask" 2>nul
if errorlevel 1 (
    echo ⚠️  flask 未安装，正在安装...
    "%PYTHON_CMD%" -m pip install flask -i https://pypi.tuna.tsinghua.edu.cn/simple
    echo ✅ flask安装完成
) else (
    echo ✅ flask 已安装
)
echo.

REM 检查requests
"%PYTHON_CMD%" -c "import requests" 2>nul
if errorlevel 1 (
    echo ⚠️  requests 未安装，正在安装...
    "%PYTHON_CMD%" -m pip install requests -i https://pypi.tuna.tsinghua.edu.cn/simple
    echo ✅ requests 安装完成
) else (
    echo ✅ requests 已安装
)
echo.

REM 检查tqdm
"%PYTHON_CMD%" -c "import tqdm" 2>nul
if errorlevel 1 (
    echo ⚠️  tqdm 未安装，正在安装...
    "%PYTHON_CMD%" -m pip install tqdm -i https://pypi.tuna.tsinghua.edu.cn/simple
    echo ✅ tqdm 安装完成
) else (
    echo ✅ tqdm 已安装
)
echo.

echo [4/5] IPFS 环境检测...
ipfs --version >nul 2>&1
if %errorlevel% equ 0 (
    echo ✅ IPFS 环境已安装
    ipfs swarm peers >nul 2>&1
    echo ⚠️  IPFS 已安装，但未启动节点
    echo 如需上传请cmd运行：ipfs daemon
) else (
    echo ❌ IPFS 未安装，将无法使用上传功能
)
echo.

echo [5/5] 环境检查完成！
echo.
echo ======================================
echo           依赖安装状态汇总
echo ======================================
"%PYTHON_CMD%" -c "import torch; print('torch:', torch.__version__)" 2>nul || echo torch: ❌ 未安装
"%PYTHON_CMD%" -c "import torchvision; print('torchvision: ✓')" 2>nul || echo torchvision: ❌ 未安装
"%PYTHON_CMD%" -c "from PIL import Image; print('Pillow: ✓')" 2>nul || echo Pillow: ❌ 未安装
"%PYTHON_CMD%" -c "import numpy; print('numpy:', numpy.__version__)" 2>nul || echo numpy: ❌ 未安装
"%PYTHON_CMD%" -c "import flask; print('flask: ✓')" 2>nul || echo flask: ❌ 未安装
"%PYTHON_CMD%" -c "import requests; print('requests: ✓')" 2>nul || echo requests: ❌ 未安装
"%PYTHON_CMD%" -c "import tqdm; print('tqdm: ✓')" 2>nul || echo tqdm: ❌ 未安装
echo ======================================
echo.
pause
goto MAIN_MENU

:EMBED
cls
echo ======================================
echo             嵌入水印
echo ======================================
echo.

if not defined PYTHON_CMD (
    echo ❌ 请先配置Python路径！
    pause
    goto CONFIG_PYTHON
)

if not exist "embed_watermark.py" (
    echo ❌ 找不到 embed_watermark.py 文件！
    echo 请确保该文件在当前目录下
    pause
    goto MAIN_MENU
)

echo 正在运行水印嵌入程序...
echo.
"%PYTHON_CMD%" embed_watermark.py

echo.
echo ✅ 嵌入完成！
echo.
pause
goto MAIN_MENU

:EXTRACT
cls
echo ======================================
echo             提取水印
echo ======================================
echo.

if not defined PYTHON_CMD (
    echo ❌ 请先配置Python路径！
    pause
    goto CONFIG_PYTHON
)

if not exist "extract_watermark.py" (
    echo ❌ 找不到 extract_watermark.py 文件！
    echo 请确保该文件在当前目录下
    pause
    goto MAIN_MENU
)

echo 正在运行水印提取程序...
echo.
"%PYTHON_CMD%" extract_watermark.py

echo.
echo ✅ 提取完成！
echo.
pause
goto MAIN_MENU

:WEB
cls
echo ======================================
echo       启动Web界面（推荐使用）
echo ======================================
echo.
echo 启动后访问：http://127.0.0.1:5000
echo 关闭窗口即可停止服务
echo.

if not defined PYTHON_CMD (
    echo ❌ 请先配置Python路径！
    pause
    goto CONFIG_PYTHON
)

if not exist "app.py" (
    echo ❌ 找不到 app.py 文件！
    echo 请确保Web服务文件已放入当前目录
    pause
    goto MAIN_MENU
)

echo 正在启动Web系统...
echo.
"%PYTHON_CMD%" app.py

echo.
pause
goto MAIN_MENU

:EXIT
echo.
echo 感谢使用 AIGC 版权溯源系统！
timeout /t 2 >nul
exit /b