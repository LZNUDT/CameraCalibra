// mono_calib.cpp
// 单目相机标定程序（张正友法 + 棋盘格）
// 编译环境: Windows + Visual Studio + OpenCV 4.12.0

#include <opencv2/opencv.hpp>
#include <iostream>
#include <iomanip>    // std::setw, std::setprecision, std::fixed
#include <fstream>
#include <filesystem>

namespace fs = std::filesystem;

int main(int argc, char** argv)
{
	// ===================== 参数配置 =====================
	// 棋盘格参数（根据实际标定板修改）
	const cv::Size boardSize(11, 8);         // 棋盘格内角点：列数 × 行数
	const float squareSize = 50.0f;          // 方格边长（mm），用直尺实测

	// 图像路径（存放标定图片的文件夹）
	const std::string imageDir = "E:\\Script_Space\\VisualStudioCode\\OpenCVCameraCalibra\\picture\\left";

	// 可视化输出目录（角点检测 + 重投影对比图）
	const std::string visualDir = "E:\\Script_Space\\VisualStudioCode\\OpenCVCameraCalibra\\picture\\left\\visual";
	fs::create_directories(visualDir);  // 自动创建目录（如不存在）

	// 输出文件路径
	const std::string outputFile = "E:\\Script_Space\\VisualStudioCode\\OpenCVCameraCalibra\\picture\\left\\mono_calib_result.yml";

	// 亚像素精化参数
	const cv::Size subPixWinSize(11, 11);  // 亚像素角点搜索窗口大小：在11×11邻域内精确定位角点
	const cv::TermCriteria subPixCriteria(
		cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, 50, 0.001);
	// 迭代终止条件：最多迭代50次，或角点位置变化小于0.001像素时停止（提高精度）

	// ===================== 准备世界坐标 =====================
	std::vector<std::vector<cv::Point3f>> objectPoints;  // 每张图像对应的棋盘格三维世界坐标集合
	std::vector<cv::Point3f> obj;                        // 单张棋盘格的世界坐标（假设标定板位于Z=0平面）
	for (int i = 0; i < boardSize.height; i++) {
		for (int j = 0; j < boardSize.width; j++) {
			// 左上角为原点，每个格子 squareSize mm，Z坐标始终为0
			obj.push_back(cv::Point3f(j * squareSize, i * squareSize, 0.0f));
		}
	}

	// ===================== 读取图像并检测角点 =====================
	std::vector<std::vector<cv::Point2f>> imagePoints;
	std::vector<std::string> imageFilePaths;  // 记录每张成功检测图像的原始路径，用于重投影可视化
	cv::Size imageSize;

	std::cout << "[INFO] 正在读取图像并检测角点..." << std::endl;

	// 遍历标定图像文件夹，逐张读取并检测棋盘格角点
	for (const auto& entry : fs::directory_iterator(imageDir))
	{
		std::string ext = entry.path().extension().string();
		// 将扩展名转为小写，便于统一比对
		std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
		if (ext != ".jpg" && ext != ".png" && ext != ".bmp") continue;

		// 读取图像（支持中文路径）
		cv::Mat img = cv::imread(entry.path().string());
		if (img.empty())
		{
			std::cerr << "[WARN] 无法读取: " << entry.path() << std::endl;
			continue;
		}

		// 记录图像尺寸（所有标定图像尺寸应一致）
		imageSize = img.size();
		cv::Mat gray;
		// 转为灰度图：角点检测在灰度图上效率更高
		cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);

		std::vector<cv::Point2f> corners;  // 存储检测到的二维角点坐标

		// 使用 findChessboardCornersSB：基于扇形棋盘格的精确检测算法（OpenCV≥4.5 可用）
		// 比传统 findChessboardCorners 角点定位精度更高，有助于降低重投影误差
		// SB版本支持的标志: CALIB_CB_NORMALIZE_IMAGE, CALIB_CB_EXHAUSTIVE, CALIB_CB_ACCURACY
		// 注意: SB版本不支持 CALIB_CB_ADAPTIVE_THRESH / CALIB_CB_FAST_CHECK，否则报错
		bool found = cv::findChessboardCornersSB(gray, boardSize, corners,
			cv::CALIB_CB_NORMALIZE_IMAGE + cv::CALIB_CB_EXHAUSTIVE);

		if (found)
		{
			// 亚像素级角点精确定位：在初始角点邻域内迭代搜索，精度可达0.1像素
			cv::cornerSubPix(gray, corners, subPixWinSize, cv::Size(-1, -1), subPixCriteria);
			// 将检测成功的图像角点和对应世界坐标分别存储
			imagePoints.push_back(corners);
			objectPoints.push_back(obj);
			imageFilePaths.push_back(entry.path().string());  // 记录原始图像路径

			// 可视化：在图像上绘制检测到的角点（绿色十字标记）并标注文件名
			cv::Mat visualImg = img.clone();
			cv::drawChessboardCorners(visualImg, boardSize, corners, found);
			cv::putText(visualImg, entry.path().filename().string(), cv::Point(10, 30),
				cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 0), 2);
			// 保存可视化图片到 visual 目录
			std::string visualFile = visualDir + "\\" + entry.path().filename().string();
			cv::imwrite(visualFile, visualImg);

			std::cout << "[OK] 检测成功: " << entry.path().filename()
				<< " | 角点数: " << corners.size() << std::endl;
		}
		else {
			std::cerr << "[FAIL] 未检测到角点: " << entry.path().filename() << std::endl;
		}
	}

	if (imagePoints.size() < 5)
	{
		std::cerr << "[ERROR] 成功检测角点的图像不足 5 张，请检查图像或棋盘格参数！" << std::endl;
		return -1;
	}

	std::cout << "[INFO] 共检测到 " << imagePoints.size() << " 张有效图像" << std::endl;

	// ===================== 执行标定 =====================
	// 相机内参矩阵 K (3x3)：[fx, 0, cx; 0, fy, cy; 0, 0, 1]
	cv::Mat cameraMatrix = cv::Mat::eye(3, 3, CV_64F);
	// 畸变系数向量 (5x1)：[k1, k2, p1, p2, k3]
	//   k1,k2 — 径向畸变系数，p1,p2 — 切向畸变系数，k3 — 高阶径向畸变
	cv::Mat distCoeffs = cv::Mat::zeros(5, 1, CV_64F);
	// 每张图像对应的旋转向量和平移向量（外参）
	std::vector<cv::Mat> rvecs, tvecs;

	int flags = 0;  // 默认标定所有内参
	// 可选标志:
	// cv::CALIB_FIX_PRINCIPAL_POINT   — 固定主点
	// cv::CALIB_FIX_FOCAL_LENGTH      — 固定焦距
	// cv::CALIB_ZERO_TANGENT_DIST     — 切向畸变设为 0
	// cv::CALIB_RATIONAL_MODEL        — 使用 k3（8 参数模型）

	std::cout << "[INFO] 正在执行标定..." << std::endl;

	// 核心标定函数：使用张正友标定法，通过最小化重投影误差求解内参和每帧外参
	// 返回值 rms 为标定后的总体重投影均方根误差（单位：像素）
	double rms = cv::calibrateCamera(objectPoints, imagePoints, imageSize,
		cameraMatrix, distCoeffs, rvecs, tvecs, flags);

	std::cout << "[RESULT] 标定完成！RMS 重投影误差: " << rms << " pixels" << std::endl;

	// ===================== 计算每帧重投影误差 =====================
	// 将世界坐标通过标定得到的内外参投影回图像平面，与原始检测角点求偏差
	// 重投影误差越小，说明标定结果越准确
	double totalErr = 0;
	int totalPoints = 0;
	for (size_t i = 0; i < imagePoints.size(); i++)
	{
		std::vector<cv::Point2f> projPoints;
		// 根据世界坐标obj、旋转向量rvecs[i]、平移向量tvecs[i]、内参和畸变，计算投影点
		cv::projectPoints(obj, rvecs[i], tvecs[i], cameraMatrix, distCoeffs, projPoints);

		// 计算该帧所有角点的平均L2距离误差（像素）
		double err = cv::norm(imagePoints[i], projPoints, cv::NORM_L2) /
			(double)imagePoints[i].size();
		totalErr += err * imagePoints[i].size();
		totalPoints += (int)imagePoints[i].size();
		std::cout << "  图像 " << i << ": 重投影误差 = " << err << " px" << std::endl;

		// 重投影可视化：在原图上同时绘制检测角点（绿圈）和重投影角点（红十字），直观对比偏差
		cv::Mat reprojectImg = cv::imread(imageFilePaths[i]);
		if (reprojectImg.empty())  // 读取失败则用白色背景
			reprojectImg = cv::Mat(imageSize, CV_8UC3, cv::Scalar(255, 255, 255));
		cv::drawChessboardCorners(reprojectImg, boardSize, imagePoints[i], true);  // 绿色：检测角点
		for (size_t j = 0; j < projPoints.size(); j++) {
			// 红色十字：重投影角点（理论位置）
			cv::drawMarker(reprojectImg, projPoints[j], cv::Scalar(0, 0, 255),
				cv::MARKER_CROSS, 12, 1);
			// 黄色细线：连接检测角点和重投影角点（线越短=误差越小）
			cv::line(reprojectImg, imagePoints[i][j], projPoints[j],
				cv::Scalar(0, 255, 255), 1);
		}
		cv::putText(reprojectImg, "Reproject Err: " + std::to_string(err).substr(0, 6) + " px",
			cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 200, 255), 2);
		std::string visualFile = visualDir + "\\" + std::to_string(i) + "_reproject.png";
		cv::imwrite(visualFile, reprojectImg);
	}
	std::cout << "[RESULT] 平均重投影误差: " << totalErr / totalPoints << " px" << std::endl;

	// ===================== 输出标定结果 =====================
	// 自定义矩阵美化打印函数：按行列格式输出，所有元素对齐
	auto printMatrix = [](const cv::Mat& mat, const std::string& title, int precision = 6) {
		std::cout << title << std::endl;
		std::cout << std::fixed << std::setprecision(precision);
		for (int r = 0; r < mat.rows; r++) {
			std::cout << "  [";
			for (int c = 0; c < mat.cols; c++) {
				std::cout << std::setw(precision + 6) << mat.at<double>(r, c)
					<< (c < mat.cols - 1 ? ", " : "");
			}
			std::cout << "]" << std::endl;
		}
		std::cout << std::defaultfloat;  // 恢复默认浮点格式
		};

	std::cout << "\n========== 单目标定结果 ==========" << std::endl;
	printMatrix(cameraMatrix, "相机内参矩阵 K:");
	std::cout << std::fixed << std::setprecision(6);
	std::cout << "畸变系数 (k1, k2, p1, p2, k3): ";
	std::cout << "\n  [" << distCoeffs.at<double>(0, 0)
		<< ", " << distCoeffs.at<double>(1, 0)
		<< ", " << distCoeffs.at<double>(2, 0)
		<< ", " << distCoeffs.at<double>(3, 0)
		<< ", " << distCoeffs.at<double>(4, 0) << "]" << std::endl;
	std::cout << std::defaultfloat;
	std::cout << "图像尺寸: " << imageSize.width << " x " << imageSize.height << std::endl;

	// ===================== 保存结果 =====================
	// 使用OpenCV的FileStorage以YAML格式保存标定结果
	// 相机矩阵按行分拆写入，生成的YAML文件结构紧凑、可读性强
	cv::FileStorage fs_out(outputFile, cv::FileStorage::WRITE);
	fs_out << "camera_matrix_fx" << cameraMatrix.at<double>(0, 0);
	fs_out << "camera_matrix_fy" << cameraMatrix.at<double>(1, 1);
	fs_out << "camera_matrix_cx" << cameraMatrix.at<double>(0, 2);
	fs_out << "camera_matrix_cy" << cameraMatrix.at<double>(1, 2);
	fs_out << "camera_matrix" << cameraMatrix;
	fs_out << "distortion_k1" << distCoeffs.at<double>(0, 0);
	fs_out << "distortion_k2" << distCoeffs.at<double>(1, 0);
	fs_out << "distortion_p1" << distCoeffs.at<double>(2, 0);
	fs_out << "distortion_p2" << distCoeffs.at<double>(3, 0);
	fs_out << "distortion_k3" << distCoeffs.at<double>(4, 0);
	fs_out << "distortion_coefficients" << distCoeffs;
	fs_out << "image_width" << imageSize.width;
	fs_out << "image_height" << imageSize.height;
	fs_out << "rms_reprojection_error" << rms;
	fs_out.release();  // 显式关闭文件，确保数据完整写入磁盘

	std::cout << "[INFO] 标定结果已保存至: " << outputFile << std::endl;

	return 0;
}