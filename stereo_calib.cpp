// stereo_calib.cpp
// 双目相机标定程序（张正友法 + 棋盘格）
// 编译环境: Windows + Visual Studio + OpenCV 4.12.0

#include <opencv2/opencv.hpp>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <filesystem>
#include <vector>
#include <string>
#include <algorithm>
#include <set>

// ===================== 极线约束验证宏控 =====================
// 设为 1 启用，设为 0 禁用 — 三种方式可单独或组合启用
#define VERIFY_METHOD_ORB     0   // 方式1: ORB特征点匹配 → Y偏差 + 水平极线验证
#define VERIFY_METHOD_SGBM    0   // 方式2: SGBM半全局立体匹配 → 视差图
#define VERIFY_METHOD_STITCH  1   // 方式3: 上下拼接对比图 + 水平线对齐

// ===================== 辅助函数：按数字排序文件名 =====================
// 按文件名中的数字进行排序，确保左右图像一一对应（例如 0.png < 1.png < 2.png ...）
std::vector<std::string> getSortedFiles(const std::string& directory, const std::string& ext)
{
	std::vector<std::pair<int, std::string>> files;

	for (const auto& entry : std::filesystem::directory_iterator(directory)) {
		if (entry.path().extension() == ext ||
			entry.path().extension() == ".jpg" || entry.path().extension() == ".png") {
			std::string name = entry.path().stem().string();
			// 从文件名中提取数字用于排序（如 "0" → 0, "15" → 15）
			try {
				int num = std::stoi(name);
				files.push_back({ num, entry.path().string() });
			}
			catch (...) {
				files.push_back({ 0, entry.path().string() });
			}
		}
	}

	std::sort(files.begin(), files.end());
	std::vector<std::string> result;
	for (auto& f : files) result.push_back(f.second);
	return result;
}

int main(int argc, char** argv)
{
	// ===================== 参数配置 =====================
	// 棋盘格参数（根据实际标定板修改）
	const cv::Size boardSize(11, 8);         // 内角点：列 × 行
	const float squareSize = 50.0f;          // 方格边长（mm）

	// 图像路径
	const std::string leftDir = "E:\\Script_Space\\VisualStudioCode\\OpenCVCameraCalibra\\picture\\left";
	const std::string rightDir = "E:\\Script_Space\\VisualStudioCode\\OpenCVCameraCalibra\\picture\\right";

	// 输出路径 —— 所有标定结果统一保存到此目录
	const std::string outputDir = "E:\\Script_Space\\VisualStudioCode\\OpenCVCameraCalibra\\picture\\StereoCalibrInfo";
	std::filesystem::create_directories(outputDir);  // 自动创建目录（如不存在）

	// 输出文件路径
	const std::string intrinsicsFile = outputDir + "\\intrinsics.yml";
	const std::string extrinsicsFile = outputDir + "\\extrinsics.yml";
	const std::string stereoMapsFile = outputDir + "\\stereo_maps.yml";
	const std::string rectLeftFile = outputDir + "\\rectified_left.png";
	const std::string rectRightFile = outputDir + "\\rectified_right.png";
	const std::string disparityFile = outputDir + "\\disparity.png";        // 视差灰度图
	const std::string disparityColor = outputDir + "\\disparity_color.png";  // 视差伪彩色图
	const std::string epipolarCheck = outputDir + "\\epipolar_check.png";   // 极线验证拼接图

	// 亚像素精化参数
	const cv::Size subPixWinSize(11, 11);  // 搜索窗口 11×11：在角点邻域内精确定位
	const cv::TermCriteria subPixCriteria(
		cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, 100, 0.001);
	// 迭代终止条件：最多迭代100次，或角点位置变化 < 0.001 像素时停止

	// ===================== 准备世界坐标 =====================
	// 假设标定板位于 Z=0 平面，以左上角内角点为世界坐标原点
	// 每个格子边长 squareSize（mm），逐行列生成三维坐标
	std::vector<cv::Point3f> obj;
	for (int i = 0; i < boardSize.height; i++)
		for (int j = 0; j < boardSize.width; j++)
			obj.push_back(cv::Point3f(j * squareSize, i * squareSize, 0.0f));

	// ===================== 读取图像并检测角点 =====================
	// objectPoints: 每对图像对应的棋盘格三维世界坐标集合
	// imagePointsL/R: 左右相机各自检测到的二维角点坐标集合
	std::vector<std::vector<cv::Point3f>> objectPoints;
	std::vector<std::vector<cv::Point2f>> imagePointsL, imagePointsR;
	cv::Size imageSize;

	auto leftFiles = getSortedFiles(leftDir, ".png");
	auto rightFiles = getSortedFiles(rightDir, ".png");

	if (leftFiles.size() != rightFiles.size()) {
		std::cerr << "[ERROR] 左右图像数量不匹配！左: " << leftFiles.size()
			<< ", 右: " << rightFiles.size() << std::endl;
		return -1;
	}

	std::cout << "[INFO] 共 " << leftFiles.size() << " 对图像" << std::endl;
	std::cout << "[INFO] 正在检测角点..." << std::endl;

	int successCount = 0;
	for (size_t idx = 0; idx < leftFiles.size(); idx++)
	{
		// cv::imread: 从磁盘读取图像文件，返回 BGR 三通道 cv::Mat
		//   输入: 文件路径字符串
		//   输出: cv::Mat（读取失败时为空，可用 .empty() 判断）
		cv::Mat imgL = cv::imread(leftFiles[idx]);
		cv::Mat imgR = cv::imread(rightFiles[idx]);

		if (imgL.empty() || imgR.empty())
		{
			std::cerr << "[WARN] 无法读取图像对 " << idx << std::endl;
			continue;
		}

		imageSize = imgL.size();  // 记录图像尺寸（所有标定图像应尺寸一致）
		cv::Mat grayL, grayR;
		// cv::cvtColor: 颜色空间转换，BGR → 灰度，角点检测在单通道图像上效率更高
		//   输入: 源图像, 目标图像, 转换码
		cv::cvtColor(imgL, grayL, cv::COLOR_BGR2GRAY);
		cv::cvtColor(imgR, grayR, cv::COLOR_BGR2GRAY);

		std::vector<cv::Point2f> cornersL, cornersR;
		// cv::findChessboardCorners: 棋盘格内角点检测
		//   输入: 灰度图, 棋盘格内角点尺寸(列×行), 检测标志(自适应阈值+图像归一化)
		//   输出: corners (检测到的角点坐标向量), 返回 bool (是否成功检测)
		bool foundL = cv::findChessboardCorners(grayL, boardSize, cornersL,
			cv::CALIB_CB_ADAPTIVE_THRESH + cv::CALIB_CB_NORMALIZE_IMAGE);
		bool foundR = cv::findChessboardCorners(grayR, boardSize, cornersR,
			cv::CALIB_CB_ADAPTIVE_THRESH + cv::CALIB_CB_NORMALIZE_IMAGE);

		if (foundL && foundR)
		{
			// cv::cornerSubPix: 亚像素级角点精确定位，在初始角点邻域内迭代搜索
			//   输入: 灰度图, 初始角点(输入输出), 搜索窗口大小(11×11),
			//         零区大小(-1,-1表示不使用), 迭代终止条件
			//   输出: corners 被精化到亚像素精度（精度优于0.1像素）
			cv::cornerSubPix(grayL, cornersL, subPixWinSize, cv::Size(-1, -1), subPixCriteria);
			cv::cornerSubPix(grayR, cornersR, subPixWinSize, cv::Size(-1, -1), subPixCriteria);

			// 保存左右图像各自检测到的角点及对应的世界坐标
			imagePointsL.push_back(cornersL);
			imagePointsR.push_back(cornersR);
			objectPoints.push_back(obj);
			successCount++;

			std::cout << "[OK] 图像对 " << idx << ": 角点检测成功" << std::endl;
		}
		else {
			std::cerr << "[FAIL] 图像对 " << idx
				<< ": 左=" << (foundL ? "OK" : "FAIL")
				<< " 右=" << (foundR ? "OK" : "FAIL") << std::endl;
		}
	}

	if (successCount < 5)
	{
		std::cerr << "[ERROR] 有效图像对不足 5 对，请检查！" << std::endl;
		return -1;
	}
	std::cout << "[INFO] 有效图像对: " << successCount << std::endl;

	// ===================== 双目联合标定 =====================
	// 相机内参矩阵 K (3×3)：[fx, 0, cx; 0, fy, cy; 0, 0, 1]
	cv::Mat cameraMatrixL = cv::Mat::eye(3, 3, CV_64F);
	// 畸变系数向量 (5×1)：[k1, k2, p1, p2, k3]
	//   k1,k2,k3 — 径向畸变系数，p1,p2 — 切向畸变系数
	cv::Mat distCoeffsL = cv::Mat::zeros(5, 1, CV_64F);
	cv::Mat cameraMatrixR = cv::Mat::eye(3, 3, CV_64F);
	cv::Mat distCoeffsR = cv::Mat::zeros(5, 1, CV_64F);

	// 双目外参：R(3×3)旋转矩阵、T(3×1)平移向量 — 从左相机坐标系到右相机坐标系
	cv::Mat R, T, E, F;  // 本质矩阵 E、基础矩阵 F

	// 标定标志位
	int flags = 0;
	// cv::CALIB_FIX_INTRINSIC       — 固定内参（如果已单独标定过内参）
	// cv::CALIB_USE_INTRINSIC_GUESS  — 使用初始值（需提前填充 cameraMatrix）
	// cv::CALIB_FIX_PRINCIPAL_POINT  — 固定主点
	// cv::CALIB_FIX_FOCAL_LENGTH     — 固定焦距
	// cv::CALIB_ZERO_TANGENT_DIST    — 切向畸变设为 0
	// cv::CALIB_SAME_FOCAL_LENGTH    — 左右焦距相同

	// 优化迭代终止条件：最多100次迭代，或参数变化 < 1e-6
	cv::TermCriteria calibCriteria(
		cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, 100, 1e-6);

	std::cout << "[INFO] 正在执行双目标定..." << std::endl;

	// cv::stereoCalibrate: 双目联合标定（张正友法），以左相机坐标系为世界参考系
	//   输入: objectPoints   — 每对图像的棋盘格三维世界坐标集合
	//         imagePointsL   — 左相机检测到的二维角点坐标集合
	//         imagePointsR   — 右相机检测到的二维角点坐标集合
	//         imageSize      — 图像尺寸（宽×高）
	//         flags          — 标定标志（0 = 自由优化所有参数）
	//         calibCriteria  — 优化迭代终止条件（最多100次迭代或变化<1e-6）
	//   输出: cameraMatrixL/R — 左右相机内参矩阵 K (3×3)
	//         distCoeffsL/R   — 左右相机畸变系数 (5×1): [k1,k2,p1,p2,k3]
	//         R, T            — 双目外参: 旋转矩阵(3×3) + 平移向量(3×1)，左→右
	//         E, F            — 本质矩阵(3×3) + 基础矩阵(3×3)
	//   返回: double rms      — 总体重投影均方根误差（像素），越小标定越准确
	double rms = cv::stereoCalibrate(objectPoints, imagePointsL, imagePointsR,
		cameraMatrixL, distCoeffsL, cameraMatrixR, distCoeffsR,
		imageSize, R, T, E, F,
		flags,
		calibCriteria);

	std::cout << "[RESULT] 双目标定完成！RMS: " << rms << " pixels" << std::endl;

	// ===================== 矩阵美化打印函数 =====================
	// 按行列格式对齐输出双精度矩阵，统一6位小数精度
	auto printMatrix = [](const cv::Mat& mat, const std::string& title, int precision = 6)
		{
			std::cout << title << std::endl;
			std::cout << std::fixed << std::setprecision(precision);
			for (int r = 0; r < mat.rows; r++)
			{
				std::cout << "  [";
				for (int c = 0; c < mat.cols; c++) {
					std::cout << std::setw(precision + 6) << mat.at<double>(r, c)
						<< (c < mat.cols - 1 ? ", " : "");
				}
				std::cout << "]" << std::endl;
			}
			std::cout << std::defaultfloat;
		};

	// 畸变系数美化打印函数
	auto printDistCoeffs = [](const cv::Mat& dist, const std::string& title, int precision = 6) {
		std::cout << std::fixed << std::setprecision(precision);
		std::cout << title;
		std::cout << "  [" << dist.at<double>(0, 0)
			<< ", " << dist.at<double>(1, 0)
			<< ", " << dist.at<double>(2, 0)
			<< ", " << dist.at<double>(3, 0)
			<< ", " << dist.at<double>(4, 0) << "]" << std::endl;
		std::cout << std::defaultfloat;
		};

	// ===================== 输出标定结果（控制台） =====================
	std::cout << "\n========== 双目标定结果 ==========" << std::endl;

	std::cout << "\n--- 左相机内参 ---" << std::endl;
	printMatrix(cameraMatrixL, "内参矩阵 M1:");
	printDistCoeffs(distCoeffsL, "畸变系数 D1 (k1, k2, p1, p2, k3):");

	std::cout << "\n--- 右相机内参 ---" << std::endl;
	printMatrix(cameraMatrixR, "内参矩阵 M2:");
	printDistCoeffs(distCoeffsR, "畸变系数 D2 (k1, k2, p1, p2, k3):");

	std::cout << "\n--- 双目外参 ---" << std::endl;
	printMatrix(R, "旋转矩阵 R (左→右):");
	// 平移向量 T 是 3×1 列向量，按行打印更紧凑
	std::cout << std::fixed << std::setprecision(6);
	std::cout << "平移向量 T (左→右):  ["
		<< T.at<double>(0, 0) << ", "
		<< T.at<double>(1, 0) << ", "
		<< T.at<double>(2, 0) << "]" << std::endl;
	std::cout << std::defaultfloat;
	std::cout << "基线长度: " << cv::norm(T) << " mm" << std::endl;

	// ===================== 立体校正 =====================
	// cv::stereoRectify: Bouguet 立体校正算法
	//   功能: 将左右相机图像旋转到共面且行对齐（极线水平），最小化重投影畸变
	//   输入: cameraMatrixL/R — 左右相机内参 (3×3)
	//         distCoeffsL/R   — 左右相机畸变系数 (5×1)
	//         imageSize       — 图像尺寸
	//         R, T            — 双目外参（左→右的旋转和平移）
	//         cv::CALIB_ZERO_DISPARITY — 零视差模式（使主点对齐）
	//         alpha=0         — 缩放因子（0=仅保留有效像素，1=保留所有像素+黑边）
	//         newImageSize    — 校正后图像尺寸（=原尺寸）
	//   输出: R1, R2 — 左右相机各自的校正旋转矩阵 (3×3)
	//         P1, P2 — 左右相机校正后的投影矩阵 (3×4)
	//         Q      — 深度重投影矩阵 (4×4)，用于从视差计算三维坐标: [X,Y,Z,W]^T = Q * [u,v,d,1]^T
	//         validRoiL/R — 校正后左右图像的有效像素区域（裁剪掉黑边）
	cv::Mat R1, R2, P1, P2, Q;
	cv::Rect validRoiL, validRoiR;

	cv::stereoRectify(cameraMatrixL, distCoeffsL, cameraMatrixR, distCoeffsR,
		imageSize, R, T, R1, R2, P1, P2, Q,
		cv::CALIB_ZERO_DISPARITY, 0, imageSize, &validRoiL, &validRoiR);

	std::cout << "\n--- 立体校正参数 ---" << std::endl;
	printMatrix(R1, "R1 (左校正旋转矩阵):");
	printMatrix(R2, "R2 (右校正旋转矩阵):");
	printMatrix(P1, "P1 (左投影矩阵):");
	printMatrix(P2, "P2 (右投影矩阵):");
	printMatrix(Q, "Q  (深度重投影矩阵):");
	std::cout << "左有效区域: [x=" << validRoiL.x
		<< " y=" << validRoiL.y
		<< " w=" << validRoiL.width
		<< " h=" << validRoiL.height << "]" << std::endl;
	std::cout << "右有效区域: [x=" << validRoiR.x
		<< " y=" << validRoiR.y
		<< " w=" << validRoiR.width
		<< " h=" << validRoiR.height << "]" << std::endl;

	// ===================== 生成校正映射表 =====================
	// cv::initUndistortRectifyMap: 预计算去畸变+立体校正的像素映射查找表
	//   功能: 将"去畸变"和"立体校正"两步合成为一个预计算的查找表，
	//         后续只需调用 remap() 即可实时校正，无需每次重新计算
	//   输入: cameraMatrix  — 相机内参 K (3×3)
	//         distCoeffs    — 畸变系数 (5×1)
	//         R             — 校正旋转矩阵 (3×3)，来自 stereoRectify
	//         P             — 校正后投影矩阵 (3×4)，来自 stereoRectify
	//         imageSize     — 原始图像尺寸
	//         CV_16SC2      — 映射表格式（16位有符号整数双通道），比浮点更快且省内存
	//   输出: mapL1/mapL2 — X/Y坐标映射表（尺寸同原图），每个像素存储校正后的源坐标
	cv::Mat mapL1, mapL2, mapR1, mapR2;
	cv::initUndistortRectifyMap(cameraMatrixL, distCoeffsL, R1, P1,
		imageSize, CV_16SC2, mapL1, mapL2);
	cv::initUndistortRectifyMap(cameraMatrixR, distCoeffsR, R2, P2,
		imageSize, CV_16SC2, mapR1, mapR2);

	// ===================== 极线约束验证（三种方式，宏控） =====================
	// 方式1: ORB 特征点匹配 → 绘制水平极线 + 特征点 + 统计 Y 偏差
	// 方式2: SGBM 视差图 → 上画水平线参考
	// 方式3: 上下拼接对比图 → 画水平线 + 标记特征点

	// cv::imread: 读取测试图像对（第13对，索引从0开始）
	cv::Mat testImgL = cv::imread(leftFiles[1]);
	cv::Mat testImgR = cv::imread(rightFiles[1]);

	if (!testImgL.empty() && !testImgR.empty()) {
		cv::Mat rectL, rectR;
		// cv::remap: 使用预计算映射表对图像进行去畸变+立体校正
		//   输入: 原始图像, X/Y坐标映射表, 插值方式(INTER_LINEAR=双线性插值)
		//   输出: 校正后的图像（极线已水平对齐）
		cv::remap(testImgL, rectL, mapL1, mapL2, cv::INTER_LINEAR);
		cv::remap(testImgR, rectR, mapR1, mapR2, cv::INTER_LINEAR);

		int imgWidth = rectL.cols;
		int imgHeight = rectL.rows;

		// ===== 公共 灰度图 =====
		cv::Mat grayRectL, grayRectR;
		// cv::cvtColor: BGR → 灰度，用于后续特征检测
		cv::cvtColor(rectL, grayRectL, cv::COLOR_BGR2GRAY);
		cv::cvtColor(rectR, grayRectR, cv::COLOR_BGR2GRAY);

#if VERIFY_METHOD_ORB
		// ========= 方式1: ORB 特征点匹配 + 水平极线绘制 =========
		std::cout << "\n[验证方式1] ORB 特征点 + 水平极线验证 ..." << std::endl;

		// cv::ORB::create: 创建 ORB 特征检测器，检测最多1000个特征点
		// ORB (Oriented FAST + Rotated BRIEF): 带方向的多尺度 FAST 角点检测 + 旋转不变 BRIEF 描述子
		// 注意: 特征点数量不宜过多，否则匹配精度下降且错误匹配增多
		cv::Ptr<cv::ORB> orb = cv::ORB::create(1000);
		std::vector<cv::KeyPoint> kpL, kpR;
		cv::Mat descL, descR;
		// detectAndCompute: 同时检测关键点并计算描述子
		//   输入: 灰度图, 掩码(空=全图)
		//   输出: kp (关键点向量), desc (描述子矩阵，每行一个特征点的二进制描述子)
		orb->detectAndCompute(grayRectL, cv::Mat(), kpL, descL);
		orb->detectAndCompute(grayRectR, cv::Mat(), kpR, descR);

		// ===== 比率测试(Ratio Test)匹配：不使用 crossCheck，改用 knnMatch =====
		// cv::BFMatcher: 暴力匹配器，使用汉明距离(NORM_HAMMING)比较二进制描述子
		//   参数 crossCheck=false: 关闭双向验证，改用 knnMatch + 比率测试
		cv::BFMatcher matcher(cv::NORM_HAMMING, false);
		std::vector<std::vector<cv::DMatch>> knnMatches;
		// knnMatch: 对每个左图描述子，找出右图中最近的 k 个匹配
		//   输入: 左图描述子矩阵, 右图描述子矩阵, k=2(最近的两个匹配)
		//   输出: knnMatches (每个左特征点对应的最近两个匹配)
		matcher.knnMatch(descL, descR, knnMatches, 2);

		// 比率测试(Ratio Test): 只保留最佳匹配距离 / 次佳匹配距离 < 0.75 的点对
		// 原理: 如果最佳匹配和次佳匹配距离相近，说明该点没有唯一对应，可能是错误匹配
		//       比率阈值越小，匹配越严格（Lowe 论文推荐 0.7~0.8）
		std::vector<cv::DMatch> ratioMatches;
		for (const auto& knn : knnMatches) {
			if (knn.size() >= 2) {
				if (knn[0].distance < 0.75f * knn[1].distance) {
					ratioMatches.push_back(knn[0]);
				}
			}
		}

		// 按匹配距离排序，取距离最小的前 60%（比率测试后的匹配更可靠）
		std::sort(ratioMatches.begin(), ratioMatches.end(),
			[](const cv::DMatch& a, const cv::DMatch& b) { return a.distance < b.distance; });
		int goodCount = std::max(30, (int)(ratioMatches.size() * 0.6));
		if (goodCount < (int)ratioMatches.size())
			ratioMatches.resize(goodCount);

		double totalYErr = 0, maxYErr = 0;
		int validMatchCount = 0;
		std::vector<cv::DMatch> epipolarMatches;

		for (const auto& m : ratioMatches)
		{
			double yL = kpL[m.queryIdx].pt.y;
			double yR = kpR[m.trainIdx].pt.y;
			double dy = std::abs(yL - yR);
			double dx = std::abs(kpL[m.queryIdx].pt.x - kpR[m.trainIdx].pt.x);
			// 极线约束过滤: 校正后的图像上正确匹配点 Y 坐标应几乎相同
			//   dx > 5: 排除水平方向太近的点（可能是重复检测区域）
			//   dx < imgWidth*0.8: 排除视差过大（可能跨场景）的匹配
			//   dy < 3.0: 只统计 Y 偏差 < 3 像素的匹配（极线对齐好的匹配）
			if (dx > 5 && dx < imgWidth * 0.8 && dy < 3.0) {
				totalYErr += dy;
				if (dy > maxYErr) maxYErr = dy;
				validMatchCount++;
				epipolarMatches.push_back(m);
				if (dy > 1.0) {
					std::cout << "  [WARN] 异常匹配: Y偏差=" << dy
						<< " px, 左(" << kpL[m.queryIdx].pt.x << "," << yL
						<< ") 右(" << kpR[m.trainIdx].pt.x << "," << yR << ")" << std::endl;
				}
			}
		}

		double avgYErr = validMatchCount > 0 ? totalYErr / validMatchCount : -1;
		std::cout << "[极线验证] 有效匹配点: " << validMatchCount << " 对" << std::endl;
		std::cout << "[极线验证] 平均 Y 偏差: " << avgYErr << " px  "
			<< (avgYErr < 0.5 ? "(优秀)" : (avgYErr < 1.0 ? "(良好)" : "(较差)")) << std::endl;
		std::cout << "[极线验证] 最大 Y 偏差: " << maxYErr << " px" << std::endl;

		// ① 左右匹配连线图 + 水平参考线
		cv::Mat orbMatchDraw;
		// cv::drawMatches: 将左右图像水平拼接，并绘制匹配点连线
		//   输入: 左图, 左关键点, 右图, 右关键点, 匹配列表,
		//         匹配线颜色(绿), 单点颜色(红), 掩码(空), 绘制标志
		//   输出: orbMatchDraw (左右拼接图，含匹配连线)
		cv::drawMatches(rectL, kpL, rectR, kpR, epipolarMatches, orbMatchDraw,
			cv::Scalar(0, 255, 0), cv::Scalar(0, 0, 255),
			std::vector<char>(), cv::DrawMatchesFlags::DEFAULT);

		// 在左右拼接匹配图上每隔50像素画水平线（横跨左右两块区域）
		for (int y = 50; y < imgHeight; y += 50) {
			// cv::line: 在图像上绘制线段
			//   输入: 图像, 起点坐标, 终点坐标, 颜色(BGR), 线宽
			cv::line(orbMatchDraw, cv::Point(0, y), cv::Point(imgWidth, y),
				cv::Scalar(255, 255, 0), 1);  // 左半
			cv::line(orbMatchDraw, cv::Point(imgWidth, y), cv::Point(2 * imgWidth, y),
				cv::Scalar(255, 255, 0), 1);  // 右半
		}
		// cv::imwrite: 将图像写入磁盘
		//   输入: 文件路径, 图像矩阵
		cv::imwrite(epipolarCheck, orbMatchDraw);
		std::cout << "[极线验证] 匹配连线图(带水平线): " << epipolarCheck << std::endl;

		// ② 带水平线 + 角点标记的单帧图
		// cv::Mat::clone(): 深拷贝图像，创建完全独立的副本
		cv::Mat orbRectL = rectL.clone(), orbRectR = rectR.clone();
		std::set<int> rowSet;
		for (const auto& m : epipolarMatches) rowSet.insert((int)kpL[m.queryIdx].pt.y);

		// 先在图上画所有参与匹配的特征点
		for (const auto& m : epipolarMatches) {
			cv::Point2f ptL = kpL[m.queryIdx].pt;
			cv::Point2f ptR = kpR[m.trainIdx].pt;
			double dy = std::abs(ptL.y - ptR.y);
			cv::Scalar color = (dy > 1.0) ? cv::Scalar(0, 0, 255) : cv::Scalar(0, 255, 0);
			int radius = (dy > 1.0) ? 6 : 4;
			// cv::circle: 绘制空心圆标记特征点
			//   输入: 图像, 圆心, 半径, 颜色(BGR), 线宽(正数=空心)
			cv::circle(orbRectL, ptL, radius, color, 2);
			cv::circle(orbRectR, ptR, radius, color, 2);
			// 标注偏差值
			std::ostringstream oss;
			oss << std::fixed << std::setprecision(1) << dy;
			// cv::putText: 在图像上绘制文字
			//   输入: 图像, 文本, 起始位置(左下角), 字体, 缩放, 颜色, 线宽
			cv::putText(orbRectL, oss.str(), ptL + cv::Point2f(8, -8),
				cv::FONT_HERSHEY_SIMPLEX, 0.35, color, 1);
		}

		// 每隔50像素画水平参考线
		for (int y = 50; y < imgHeight; y += 50) {
			// cv::line: 绘制线段
			cv::line(orbRectL, cv::Point(0, y), cv::Point(imgWidth, y), cv::Scalar(255, 255, 0), 1);
			cv::line(orbRectR, cv::Point(0, y), cv::Point(imgWidth, y), cv::Scalar(255, 255, 0), 1);
		}

		// 在有匹配特征点的行额外画橙色极线
		for (int row : rowSet) {
			cv::line(orbRectL, cv::Point(0, row), cv::Point(imgWidth, row), cv::Scalar(0, 200, 255), 1);
			cv::line(orbRectR, cv::Point(0, row), cv::Point(imgWidth, row), cv::Scalar(0, 200, 255), 1);
		}

		std::string orbOutL = outputDir + "\\orb_left_match.png";
		std::string orbOutR = outputDir + "\\orb_right_match.png";
		// cv::imwrite: 保存图像到磁盘
		cv::imwrite(orbOutL, orbRectL);
		cv::imwrite(orbOutR, orbRectR);
		std::cout << "[极线验证] 左图(特征点+极线): " << orbOutL << std::endl;
		std::cout << "[极线验证] 右图(特征点+极线): " << orbOutR << std::endl;
		std::cout << "[极线验证] 绿点=Y偏差小, 红点=Y偏差>1px; 黄色水平线=等距参考, 橙色线=匹配点行" << std::endl;
#endif // VERIFY_METHOD_ORB

#if VERIFY_METHOD_SGBM
		// ========= 方式2: SGBM 半全局立体匹配 → 视差图 + 水平线 =========
		std::cout << "\n[验证方式2] SGBM 半全局立体匹配 → 视差图 ..." << std::endl;

		int minDisparity = 0;
		int numDisparities = 112;   // 视差搜索范围（必须为16的整数倍）
		int blockSize = 9;          // 匹配块大小（奇数）

		// cv::StereoSGBM::create: 创建半全局块匹配(SGBM)立体匹配器
		//   参数: minDisparity         — 最小视差（通常为0）
		//         numDisparities       — 视差级数（搜索范围 = minDisparity ~ minDisparity+numDisparities）
		//         blockSize            — 匹配块大小（奇数，越大越平滑但细节丢失）
		//         P1 = 8*blockSize^2   — 控制视差平滑度的惩罚系数1（小变化惩罚）
		//         P2 = 32*blockSize^2  — 控制视差平滑度的惩罚系数2（大变化/边缘惩罚）
		//         disp12MaxDiff = 1    — 左右视差检查的最大允许差异
		//         preFilterCap = 63    — 预处理滤波器截断值
		//         uniquenessRatio = 10 — 唯一性比率（最佳匹配代价 vs 次佳，越高越严格）
		//         speckleWindowSize=200— 散斑滤波窗口（去除小面积噪声区域）
		cv::Ptr<cv::StereoSGBM> sgbm = cv::StereoSGBM::create(
			minDisparity, numDisparities, blockSize,
			8 * blockSize * blockSize,
			32 * blockSize * blockSize,
			1, 63, 10, 200
		);

		cv::Mat disparity;
		// sgbm->compute: 计算视差图
		//   输入: 左灰度校正图, 右灰度校正图
		//   输出: disparity (CV_16S格式视差图，实际视差值 = 像素值/16.0)
		sgbm->compute(grayRectL, grayRectR, disparity);

		cv::Mat dispVis, dispColor;
		// cv::Mat::convertTo: 数据类型转换，CV_16S → CV_8U，同时缩放归一化
		disparity.convertTo(dispVis, CV_8U, 255.0 / (numDisparities * 16.0));

		// 在视差灰度图上画水平线
		// cv::Mat::clone: 深拷贝
		cv::Mat dispGrayWithLine = dispVis.clone();
		// cv::cvtColor: 灰度→BGR，便于画彩色线
		cv::cvtColor(dispGrayWithLine, dispGrayWithLine, cv::COLOR_GRAY2BGR);
		for (int y = 50; y < imgHeight; y += 50)
			// cv::line: 绘制水平参考线
			cv::line(dispGrayWithLine, cv::Point(0, y), cv::Point(imgWidth, y), cv::Scalar(0, 255, 255), 1);
		// cv::imwrite: 保存灰度视差图
		cv::imwrite(disparityFile, dispGrayWithLine);

		// 伪彩色视差图 + 水平线
		// cv::applyColorMap: 将灰度图映射为伪彩色图（JET色图：蓝=远，红=近）
		//   输入: 灰度图, 目标图, 色图类型
		cv::applyColorMap(dispVis, dispColor, cv::COLORMAP_JET);
		for (int y = 50; y < imgHeight; y += 50)
			cv::line(dispColor, cv::Point(0, y), cv::Point(imgWidth, y), cv::Scalar(255, 255, 255), 1);
		cv::imwrite(disparityColor, dispColor);

		std::cout << "[视差图] 灰度视差图(带水平线): " << disparityFile << std::endl;
		std::cout << "[视差图] 伪彩视差图(带水平线): " << disparityColor << std::endl;
		std::cout << "[视差图] 暖色=近 冷色=远; 水平线用于判断图像是否已行对齐" << std::endl;
#endif // VERIFY_METHOD_SGBM

#if VERIFY_METHOD_STITCH
		// ========= 方式3: 上下拼接对比图 + 水平线 + 特征点 =========
		std::cout << "\n[验证方式3] 上下拼接对比 + 水平线 + 特征点 ..." << std::endl;

		// ③-1: 基础拼接图 + 水平参考线
		cv::Mat composite(imgHeight * 2, imgWidth, rectL.type());
		rectL.copyTo(composite(cv::Rect(0, 0, imgWidth, imgHeight)));
		rectR.copyTo(composite(cv::Rect(0, imgHeight, imgWidth, imgHeight)));

		// 中间红色分界线（加粗）
		cv::line(composite, cv::Point(0, imgHeight), cv::Point(imgWidth, imgHeight),
			cv::Scalar(0, 0, 255), 3);

		// 上下等距绿色水平线（间距 50px）
		for (int y = 50; y < imgHeight; y += 50) {
			cv::line(composite, cv::Point(0, y), cv::Point(imgWidth, y), cv::Scalar(0, 255, 0), 1);
			cv::line(composite, cv::Point(0, imgHeight + y), cv::Point(imgWidth, imgHeight + y),
				cv::Scalar(0, 255, 0), 1);
		}

		// 标注行的 Y 坐标值
		for (int y = 50; y < imgHeight; y += 50) {
			std::string yLabel = std::to_string(y);
			cv::putText(composite, yLabel, cv::Point(5, y - 2),
				cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(0, 255, 0), 1);
			cv::putText(composite, yLabel, cv::Point(5, imgHeight + y - 2),
				cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(0, 255, 0), 1);
		}

		std::string stitchOut = outputDir + "\\stitch_compare.png";
		cv::imwrite(stitchOut, composite);
		std::cout << "[拼接图] 基础拼接(带水平线): " << stitchOut << std::endl;

		// ③-2: 拼接图 + 手动提取 ORB 角点（仅圈点不做匹配验证）
		cv::Mat stitchWithKP = composite.clone();
		{
			cv::Ptr<cv::ORB> orb2 = cv::ORB::create(1500);
			std::vector<cv::KeyPoint> skpL, skpR;
			cv::Mat sdL, sdR;
			orb2->detectAndCompute(grayRectL, cv::Mat(), skpL, sdL);
			orb2->detectAndCompute(grayRectR, cv::Mat(), skpR, sdR);

			// 上半画左图特征点
			for (const auto& kp : skpL)
				cv::circle(stitchWithKP, kp.pt, 3, cv::Scalar(0, 255, 255), 1);

			// 下半画右图特征点（Y 坐标 + imgHeight 偏移）
			for (const auto& kp : skpR)
				cv::circle(stitchWithKP, cv::Point(kp.pt.x, imgHeight + kp.pt.y),
					3, cv::Scalar(0, 255, 255), 1);

			std::string stitchKPOut = outputDir + "\\stitch_with_keypoints.png";
			cv::imwrite(stitchKPOut, stitchWithKP);
			std::cout << "[拼接图] 拼接+特征点: " << stitchKPOut << std::endl;
		}

#if VERIFY_METHOD_ORB  // 仅在 ORB 方式也启用时才有 epipolarMatches 数据
		// ③-3: 拼接图 + 匹配点连线穿越分界线（直观展示极线约束质量）
		{
			cv::Mat stitchWithMatch = composite.clone();
			int drawnCount = 0;
			int maxDraw = std::min(50, (int)epipolarMatches.size());

			for (int i = 0; i < maxDraw; i++) {
				const auto& m = epipolarMatches[i];
				cv::Point2f ptL = kpL[m.queryIdx].pt;
				cv::Point2f ptR = kpR[m.trainIdx].pt;
				double dy = std::abs(ptL.y - ptR.y);

				// 上半：左图点 → 下半：右图点（Y 偏移 imgHeight）
				cv::Point ptL_adj(ptL.x, ptL.y);
				cv::Point ptR_adj(ptR.x, imgHeight + ptR.y);

				cv::Scalar color = (dy > 1.0) ? cv::Scalar(0, 0, 255) : cv::Scalar(0, 255, 0);
				cv::circle(stitchWithMatch, ptL_adj, 4, color, 2);
				cv::circle(stitchWithMatch, ptR_adj, 4, color, 2);
				cv::line(stitchWithMatch, ptL_adj, ptR_adj, color, 1);

				// 在两点的水平位置处画一条跨越分界线的虚线标记
				if (dy > 1.0) {
					// 异常匹配：用虚线标记期望的极线位置
					int midX = (ptL_adj.x + ptR_adj.x) / 2;
					cv::line(stitchWithMatch,
						cv::Point(midX - 20, ptL_adj.y), cv::Point(midX + 20, ptL_adj.y),
						cv::Scalar(0, 0, 255), 1);
					cv::line(stitchWithMatch,
						cv::Point(midX - 20, ptR_adj.y), cv::Point(midX + 20, ptR_adj.y),
						cv::Scalar(0, 0, 255), 1);
				}

				drawnCount++;
			}

			std::string stitchMatchOut = outputDir + "\\stitch_with_matches.png";
			cv::imwrite(stitchMatchOut, stitchWithMatch);
			std::cout << "[拼接图] 拼接+匹配连线(" << drawnCount << "对): " << stitchMatchOut << std::endl;
			std::cout << "[拼接图] 绿色连线=Y对齐好; 红色连线=Y偏差>1px; 虚线=左右各自的极线行位置" << std::endl;
		}
#endif // VERIFY_METHOD_ORB && VERIFY_METHOD_STITCH

		// ③-4: 单独保存带水平线的左右校正图
		{
			cv::Mat singleL = rectL.clone(), singleR = rectR.clone();
			for (int y = 50; y < imgHeight; y += 50) {
				cv::line(singleL, cv::Point(0, y), cv::Point(imgWidth, y), cv::Scalar(0, 255, 0), 1);
				cv::line(singleR, cv::Point(0, y), cv::Point(imgWidth, y), cv::Scalar(0, 255, 0), 1);
			}
			std::string sglL = outputDir + "\\rectified_left_single.png";
			std::string sglR = outputDir + "\\rectified_right_single.png";
			cv::imwrite(sglL, singleL);
			cv::imwrite(sglR, singleR);
			std::cout << "[单帧] 左校正图(带线): " << sglL << std::endl;
			std::cout << "[单帧] 右校正图(带线): " << sglR << std::endl;
		}

		std::cout << "[拼接图] 上=左相机 下=右相机; 绿线=等距水平参考; 红粗线=分界" << std::endl;
		std::cout << "[拼接图] 同一特征点在上下的 Y 偏移应对齐同一绿线行，说明极线校正正确" << std::endl;
#endif // VERIFY_METHOD_STITCH

		std::cout << "\n[INFO] 极线约束验证完毕，所有输出见: " << outputDir << std::endl;
	}

	// ===================== 保存标定结果（YAML 文件） =====================
	// cv::FileStorage: OpenCV 的序列化工具，支持 YAML/XML/JSON 格式读写矩阵
	//   FileStorage(filename, WRITE)  — 打开文件用于写入
	//   fs << "key" << mat           — 将矩阵以键值对形式写入
	//   fs.release()                  — 显式关闭文件，确保数据完整写入磁盘

	// 内参文件：左右相机的内参矩阵和畸变系数
	{
		cv::FileStorage fs(intrinsicsFile, cv::FileStorage::WRITE);
		fs << "M1" << cameraMatrixL << "D1" << distCoeffsL;
		fs << "M2" << cameraMatrixR << "D2" << distCoeffsR;
		// 独立键值：fx/fy/cx/cy 方便人工直接读取
		fs << "M1_fx" << cameraMatrixL.at<double>(0, 0);
		fs << "M1_fy" << cameraMatrixL.at<double>(1, 1);
		fs << "M1_cx" << cameraMatrixL.at<double>(0, 2);
		fs << "M1_cy" << cameraMatrixL.at<double>(1, 2);
		fs << "M2_fx" << cameraMatrixR.at<double>(0, 0);
		fs << "M2_fy" << cameraMatrixR.at<double>(1, 1);
		fs << "M2_cx" << cameraMatrixR.at<double>(0, 2);
		fs << "M2_cy" << cameraMatrixR.at<double>(1, 2);
		// 畸变系数独立键值
		fs << "D1_k1" << distCoeffsL.at<double>(0, 0);
		fs << "D1_k2" << distCoeffsL.at<double>(1, 0);
		fs << "D1_p1" << distCoeffsL.at<double>(2, 0);
		fs << "D1_p2" << distCoeffsL.at<double>(3, 0);
		fs << "D1_k3" << distCoeffsL.at<double>(4, 0);
		fs << "D2_k1" << distCoeffsR.at<double>(0, 0);
		fs << "D2_k2" << distCoeffsR.at<double>(1, 0);
		fs << "D2_p1" << distCoeffsR.at<double>(2, 0);
		fs << "D2_p2" << distCoeffsR.at<double>(3, 0);
		fs << "D2_k3" << distCoeffsR.at<double>(4, 0);
		fs << "image_width" << imageSize.width;
		fs << "image_height" << imageSize.height;
		fs << "rms_reprojection_error" << rms;
		fs.release();
	}

	// 外参文件：双目外参、校正矩阵、有效区域
	{
		cv::FileStorage fs(extrinsicsFile, cv::FileStorage::WRITE);
		fs << "R" << R << "T" << T;
		fs << "R1" << R1 << "R2" << R2;
		fs << "P1" << P1 << "P2" << P2;
		fs << "Q" << Q;
		fs << "E" << E << "F" << F;
		// cv::norm(T): 计算向量 T 的 L2 范数（欧几里得长度），即基线长度(mm)
		fs << "baseline_mm" << cv::norm(T);
		// cv::Rect 不支持直接序列化，拆解为 x/y/width/height 四个字段
		fs << "validRoiL_x" << validRoiL.x;
		fs << "validRoiL_y" << validRoiL.y;
		fs << "validRoiL_width" << validRoiL.width;
		fs << "validRoiL_height" << validRoiL.height;
		fs << "validRoiR_x" << validRoiR.x;
		fs << "validRoiR_y" << validRoiR.y;
		fs << "validRoiR_width" << validRoiR.width;
		fs << "validRoiR_height" << validRoiR.height;
		fs.release();
	}

	// 校正映射表：供后续实时校正使用，避免每次重新计算
	{
		cv::FileStorage fs(stereoMapsFile, cv::FileStorage::WRITE);
		fs << "mapL1" << mapL1 << "mapL2" << mapL2;
		fs << "mapR1" << mapR1 << "mapR2" << mapR2;
		fs << "image_width" << imageSize.width;
		fs << "image_height" << imageSize.height;
		fs.release();
	}

	std::cout << "\n[INFO] 标定结果已保存到: " << outputDir << std::endl;
	std::cout << "  内参:     intrinsics.yml" << std::endl;
	std::cout << "  外参:     extrinsics.yml" << std::endl;
	std::cout << "  映射表:   stereo_maps.yml" << std::endl;
	std::cout << "  校正图像: rectified_left.png / rectified_right.png" << std::endl;

	return 0;
}
