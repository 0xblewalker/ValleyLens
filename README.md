# 谷地投影 · ValleyLens

[下载 Windows 免安装版](https://github.com/0xblewalker/ValleyLens/releases/latest) · [查看更新](https://github.com/0xblewalker/ValleyLens/releases) · [反馈问题](https://github.com/0xblewalker/ValleyLens/issues)

在发布页的 **Assets** 里下载文件名以 **Windows-x64.zip** 结尾的压缩包，解压后双击 EXE 即可。GitHub 自动生成的 Source code 压缩包供开发者使用。

星布谷地 Windows 平面施工辅助工具。导入谷地工坊的 JSON 存档或 Excel 地形图，在游戏窗口上方显示可穿透点击的彩色图纸。自己动手施工，工具负责标格子。

## 快速开始

1. Windows 10/11 x64 用户可双击 `ValleyLens-0.5.0.exe`，无需另装 Python。也可以把 JSON 或 XLSX 拖到 EXE 图标上启动。单文件启动时需要解压到系统临时目录，请留出空间并等待几秒。使用源码时请安装 64 位 Python 3.11（含 Tcl/Tk），解压到可写文件夹并双击 `start.cmd`。只有源码版的首次安装需要联网下载依赖。
2. 在 [PetitMaker 谷地工坊](https://github.com/Stry233/PetitMaker) 导出 JSON 存档（petitmaker.map v3）或 Excel 地形图（petitmaker-terrain v1，.xlsx）。点击「导入图纸」选择文件。支持禾夏和塔法，尺寸均为 169 × 140。小地图上悬停可读坐标和目标层数。
3. 打开游戏的地形改造界面，使用无边框窗口，朝北拉远。鼠标悬停平地露出白格，保持缩放固定。
4. 点击「海岸对齐并投影」，切回游戏，让多个不同宽度的黄线拐角入镜。也可用「友邻中心对齐并投影」，让广场花心和旁边平地同时入镜。停稳等待两帧复核，匹配成功后会自动显示。
5. 核对至少两个相距较远的拐角和附近白格。若位置不符，先停止投影再换一个地标。Alt+Tab 切出隐藏投影，换好图层后切回游戏，点「停止投影」结束捕获。

## 导入说明

- Excel 需保留信息表、原始坐标和格值。按[工坊的地形表定义](https://github.com/Stry233/PetitMaker/blob/HEAD/src/io/save/terrain-sheet.ts)识别层号和水体，支持区域图，区域外没有目标。仅按单元格数值读取，不执行公式，水流箭头不影响高度。
- 分享图请先在谷地工坊中导入并转存 JSON。普通图片、分享链接、建筑、装饰和自定义星球暂不支持。
- 海图上的薄荷绿线是施工边界，金点是友邻中心。地图上的青色表示水体，实际投影中山上水保留高度底色并加青框。

## 透明度和快捷键

地图下方的滑杆调节整张投影的透明度，范围 0% 到 85%，默认 24%。数值越大，图纸越淡。完全隐藏请使用「隐藏投影」或快捷键。

| 全局快捷键 | 功能 |
| --- | --- |
| Ctrl + Alt + PgUp | 升一层，最高第 10 层 |
| Ctrl + Alt + PgDn | 降一层，顶面最低第 1 层，逐层堆山最低第 2 层 |
| Ctrl + Alt + H | 隐藏或恢复投影，保留捕获和跟踪 |

切层键从上次所选层继续，分色或水体视图会切到本层顶面。快捷键在开始对齐后注册，在停止、切换星球或关闭时释放。使用期间即使切到其他程序也会响应。若组合键被占用，窗口会提示，可以改用按钮。需要结束捕获时请点「停止投影」。

## 图层

| 视图 | 显示内容 |
| --- | --- |
| 全岛分色 | 2–10 层分别着色，青框标水，山上水保留山体底色 |
| 只看水体 | 所有高度的水体，以青色填充 |
| 只看山体 | 目标高度大于 0 的格子，含山上水 |
| 本层顶面 | 只显示目标高度等于所选层的格子。第 1 层仅标平地水体 |
| 逐层堆山 | 目标高度大于或等于所选层的格子。选第 2 层时也显示第 3–10 层所需的地基 |

界面采用[谷地工坊的游戏层号](https://github.com/Stry233/PetitMaker/blob/HEAD/src/core/game/profile.ts)，图纸高度 0–9 对应第 1–10 层。从平地堆五次就是第 6 层。点数字切换顶面。逐层堆山模式下，点 2–10 保持该模式。格数以图纸为准，水体与山体有重叠，全岛计数按格去重。图纸不记录已完成进度。

点顶部「禾夏」或「塔法」切换定位边界。导入时自动选星球，本次运行中各记住一份图纸。若另一星球还没有图纸，会沿用当前图纸的坐标，不自动裁剪或改写原文件。换星球会停止投影，请重新对齐。

## 定位和局限

- 所有图层使用同一个平地投影。颜色表示目标高度。高地顶面会有透视偏移，不能保证照着山顶逐格点击都准确。
- 禾夏使用玩家核对的 564 段施工边界。塔法的 568 段为根据模板差异推算的实验数据，尚未实机核验。两者都以 X89、Y81 为花心候选。可对照 [禾夏模板](https://github.com/Stry233/PetitMaker/blob/HEAD/src/config/maps/hexia.json) 和 [塔法模板](https://github.com/Stry233/PetitMaker/blob/HEAD/src/config/maps/tafa.json)。
- 白格不足时可能进入黄线粗定位。直线或重复台阶不足以确定全岛位置。缓慢平移镜头，避免旋转和变焦。跟踪中断时返回之前经过的地标，或再次点击对齐。
- 游戏更新、遮挡、截图权限或独占全屏都可能影响检测。遇到错位请停止使用并重新定位。

## 数据与开发

只捕获指定游戏窗口，帧与跟踪特征在内存中处理。程序不读取游戏缓存或进程内存，不发送游戏输入，不上传图纸或截图。自行了解游戏对外部叠加工具的规则。非官方项目。

`blueprint.py` 解析图纸、生成图层，`boundaries.json` 保存禾夏线段和塔法差异，`shore_lock.py` 与 `shore_survey.py` 匹配边界，`vision.py` 跟踪画面，`app.py` 管理界面与投影。

手动安装和测试（PowerShell）

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -v
.\.venv\Scripts\python.exe app.py
```

提交问题请注明岛型、模式、分辨率和复现步骤。请先遮挡 UID 等信息，无需上传完整图纸。

## 构建单文件 EXE

在安装运行依赖的虚拟环境中执行以下命令。打包时需保留仓库内的许可证文件。自检使用合成图纸，不需要游戏。

```powershell
.\.venv\Scripts\python.exe -m pip install pyinstaller==6.22.3
.\.venv\Scripts\python.exe build.py
Start-Process -FilePath .\dist\ValleyLens-0.5.0.exe -ArgumentList '--self-test' -Wait -PassThru | Select-Object ExitCode
```

项目原创代码采用 MIT 许可。游戏、编辑器及玩家图纸归各自权利人所有。

