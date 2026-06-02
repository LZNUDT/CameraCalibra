# CameraCalibra - OpenCV 相机标定工具

> 单目/双目相机标定程序，基于张正友标定法 + 棋盘格。

## 1. 环境要求

| 组件            | 版本              |
| ------------- | --------------- |
| Visual Studio | 2022 (v143 工具集) |
| OpenCV        | 4.12.0          |
| C++ 标准        | C++17           |
| 平台            | x64             |

## 2. OpenCV 配置

### 安装路径

```
F:\Software\Opencv4.12.0\opencv
```

### 工程属性配置 (Visual Studio)

在 `.vcxproj` 中通过 `$(OpenCV_ROOT)` 属性统一管理，修改一处即可全局生效：

```xml
<PropertyGroup Label="UserMacros">
  <OpenCV_ROOT>F:\Software\Opencv4.12.0\opencv\build</OpenCV_ROOT>
</PropertyGroup>
```

### 各配置项展开

| 配置项            | 路径                            |
| -------------- | ----------------------------- |
| 包含目录 (Include) | `$(OpenCV_ROOT)\include`      |
| 库目录 (Lib)      | `$(OpenCV_ROOT)\x64\vc16\lib` |
| Debug 库        | `opencv_world4120d.lib`       |
| Release 库      | `opencv_world4120.lib`        |

### 关键工程设置

| 设置项      | 值                         |
| -------- | ------------------------- |
| C++ 语言标准 | ISO C++17 (`stdcpp17`)    |
| 字符集      | Unicode                   |
| 子系统      | Console                   |
| 平台工具集    | Visual Studio 2022 (v143) |

### 如果迁移到其他电脑

修改 `.vcxproj` 中 `UserMacros` 区域的 `OpenCV_ROOT` 为本地 OpenCV 安装路径：

```xml
<OpenCV_ROOT>你的OpenCV路径\build</OpenCV_ROOT>
```

## 3. 文件结构

```
OpenCVCameraCalibra/
├── mono_calib.cpp              # 单目标定程序
├── stereo_calib.cpp            # 双目标定程序
├── OpenCVCameraCalibra.vcxproj # VS 工程文件
├── picture/                    # 标定图片
│   ├── left/                   # 左相机图像
│   └── right/                  # 右相机图像
└── StereoCalibrInfo/           # 双目标定输出
```

## 4. 单目标定 (mono_calib.cpp) 功能

| 阶段      | 功能                                         | 说明                                                    |
| ------- | ------------------------------------------ | ----------------------------------------------------- |
| 1. 角点检测 | `findChessboardCornersSB` + `cornerSubPix` | 遍历 `picture/left/` 中所有图片，检测棋盘格内角点（亚像素精度 ≤0.1px）       |
| 2. 标定求解 | `calibrateCamera`                          | 张正友标定法，解算相机内参矩阵 K、畸变系数 D，返回 RMS 重投影误差                 |
| 3. 误差评估 | `projectPoints` 逐帧计算                       | 输出每帧重投影误差，统计总体平均误差                                    |
| 4. 结果输出 | `FileStorage` YAML 格式                      | 保存内参 (fx/fy/cx/cy)、畸变 (k1/k2/p1/p2/k3)、图像尺寸、RMS 误差    |
| 5. 可视化  | 角点检测图 + 重投影对比图                             | 输出到 `picture/left/visual/`，绿色=检测角点，红色十字=理论投影点，黄线=误差连线 |

## 5. 双目标定 (stereo_calib.cpp) 功能

| 阶段 | 功能 | 说明 |
| --- | --- | --- |
| 1. 角点检测 | `findChessboardCorners` + `cornerSubPix` | 遍历 `picture/left/` 和 `picture/right/` 中所有图像对，检测棋盘格内角点（亚像素精度 ≤0.1px），左右图像必须同时成功才纳入标定 |
| 2. 双目联合标定 | `stereoCalibrate` | 张正友双目标定法，同时优化左右相机内参 (K1/K2)、畸变 (D1/D2)、外参 (R/T)，返回 RMS 重投影误差 |
| 3. 立体校正 | `stereoRectify` | Bouguet 算法，将左右图像旋转到共面且行对齐（极线水平），输出校正旋转矩阵 R1/R2、投影矩阵 P1/P2、深度重投影矩阵 Q |
| 4. 校正映射表 | `initUndistortRectifyMap` | 预计算去畸变+立体校正的像素查找表（CV_16SC2 格式），后续 `remap()` 实时校正无需重复计算 |
| 5. 极线约束验证 | 三种可视化验证方式（宏控切换） | 见下方 5.1~5.3 详细说明 |
| 6. 结果输出 | `FileStorage` YAML 格式 | 内参 (intrinsics.yml)、外参 (extrinsics.yml)、校正映射表 (stereo_maps.yml)，含 fx/fy/cx/cy、畸变系数、R/T/E/F、Q 矩阵等完整参数 |

### 5.1 验证方式1: ORB 特征点匹配 + 水平极线 (VERIFY_METHOD_ORB)

| 步骤 | 功能 | 说明 |
| --- | --- | --- |
| ORB 特征检测 | `ORB::create(1000)` + `detectAndCompute` | 在校正后灰度图上检测最多 1000 个 ORB 特征点（FAST 角点 + BRIEF 描述子） |
| Ratio Test 匹配 | `BFMatcher` + `knnMatch(k=2)` | 比率测试（阈值 0.75）：仅保留最佳匹配距离远小于次佳匹配的特征点对，过滤歧义匹配 |
| 极线约束过滤 | `|Y_L - Y_R| < 3.0` + `dx > 5` + `dx < 0.8W` | 校正后正确匹配点 Y 坐标应相同；排除过近和视差过大的异常匹配 |
| Y 偏差统计 | 计算平均/最大 Y 偏差 | 平均 < 0.5px 优秀，< 1.0px 良好，> 1.0px 较差 |
| 可视化输出 | `epipolar_check.png`、`orb_left_match.png`、`orb_right_match.png` | 匹配连线图 + 带水平线/特征点的单帧图，绿色点=对齐好，红色点=Y 偏差>1px |

### 5.2 验证方式2: SGBM 立体匹配 → 视差图 (VERIFY_METHOD_SGBM)

| 步骤 | 功能 | 说明 |
| --- | --- | --- |
| SGBM 视差计算 | `StereoSGBM::create` + `compute` | 半全局块匹配算法，搜索范围 112 视差级，块大小 9×9 |
| 灰度视差图 | `convertTo(CV_8U)` | 输出 `disparity.png`，像素亮度 = 视差值（越亮越近），叠加水平黄线验证行对齐 |
| 伪彩色视差图 | `applyColorMap(COLORMAP_JET)` | 输出 `disparity_color.png`，暖色=近、冷色=远，直观展示深度分布 |

### 5.3 验证方式3: 上下拼接对比图 (VERIFY_METHOD_STITCH)

| 步骤 | 功能 | 说明 |
| --- | --- | --- |
| 基础拼接图 | 上下拼接左/右校正图 | 输出 `stitch_compare.png`，上半=左相机，下半=右相机，红色粗线分界，绿色水平线+坐标标注（间距 50px） |
| 特征点叠加 | ORB 特征点圈注 | 输出 `stitch_with_keypoints.png`，黄色空心圆标记左右图各自的 ORB 特征点 |
| 匹配连线图 | ORB 匹配点跨分界线连线 | 输出 `stitch_with_matches.png`，绿色连线=Y 对齐好，红色连线=Y 偏差>1px（需同时启用方式1） |
| 单帧校正图 | 左右独立保存 | 输出 `rectified_left_single.png` / `rectified_right_single.png`，叠加绿色水平参考线 |

## 6. 编译与运行

### 编译 mono_calib.cpp（单目标定）

1. 用 Visual Studio 2022 打开 `OpenCVCameraCalibra.vcxproj`
2. 选择 **Debug|x64** 或 **Release|x64**
3. 右键 `stereo_calib.cpp` → "从生成中排除"（确保只编译 `mono_calib.cpp`）
4. 生成 → 生成解决方案 (Ctrl+Shift+B)

### 编译 stereo_calib.cpp（双目标定）

1. 右键 `stereo_calib.cpp` → "从生成中排除" → 取消勾选
2. 右键 `mono_calib.cpp` → "从生成中排除"
3. 生成 → 生成解决方案

> **注意**：两个 `main()` 函数不能同时编译，需在 VS 中排除其中一个。

## 7. 标定板参数

| 参数   | 值      |
| ---- | ------ |
| 内角点  | 11 × 8 |
| 方格边长 | 50 mm  |
