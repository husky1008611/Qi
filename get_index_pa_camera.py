import cv2
import numpy as np
import time


def camera_calibration_live():
    # 设置棋盘格尺寸 (内角点数量)
    chessboard_size = (9, 6)  # 10x7的棋盘格有9x6个内角点
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    # 准备3D点坐标 (棋盘格每个方格边长为2.2cm)
    square_size = 2.2
    objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)

    # 存储所有图像的对象点和图像点
    objpoints = []  # 3D点
    imgpoints = []  # 2D图像点

    # 初始化摄像头
    cap = cv2.VideoCapture(0)  # 0表示默认摄像头，可改为1,2等

    if not cap.isOpened():
        print("错误：无法打开摄像头")
        return

    # 设置摄像头分辨率（可选）
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("=== 相机标定程序 ===")
    print("操作说明:")
    print("- 将棋盘格标定板放在摄像头前")
    print("- 按 SPACE 键保存当前标定图像")
    print("- 按 ENTER 键开始标定 (建议至少收集15张图像)")
    print("- 按 ESC 键退出程序")
    print("- 按 'r' 键重置已收集的图像")

    saved_images = 0
    min_images = 15  # 建议的最少图像数量

    while True:
        ret, frame = cap.read()
        if not ret:
            print("错误：无法读取摄像头画面")
            break

        # 转换为灰度图
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 查找棋盘格角点
        ret_chess, corners = cv2.findChessboardCorners(gray, chessboard_size, None)

        # 复制原图用于显示
        display_frame = frame.copy()

        if ret_chess:
            # 精确化角点位置
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

            # 绘制角点
            cv2.drawChessboardCorners(display_frame, chessboard_size, corners2, ret_chess)

            # 显示提示信息
            cv2.putText(display_frame, "Chessboard detected! Press SPACE to save",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            cv2.putText(display_frame, "Chessboard not detected",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # 显示已保存图像数量
        cv2.putText(display_frame, f"Saved images: {saved_images}/{min_images}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        # 显示操作提示
        cv2.putText(display_frame, "SPACE: Save | ENTER: Calibrate | ESC: Exit | R: Reset",
                    (10, display_frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow('Camera Calibration', display_frame)

        key = cv2.waitKey(1) & 0xFF

        if key == 27:  # ESC键退出
            break
        elif key == ord(' '):  # 空格键保存图像
            if ret_chess:
                objpoints.append(objp)
                imgpoints.append(corners2)
                saved_images += 1
                print(f"已保存第 {saved_images} 张标定图像")

                # 短暂显示保存成功
                temp_frame = display_frame.copy()
                cv2.putText(temp_frame, "Image Saved!", (250, 250),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
                cv2.imshow('Camera Calibration', temp_frame)
                cv2.waitKey(500)
            else:
                print("警告：未检测到棋盘格，无法保存")
        elif key == 13:  # ENTER键开始标定
            if saved_images >= min_images:
                print(f"\n开始使用 {saved_images} 张图像进行相机标定...")
                break
            else:
                print(f"警告：建议至少收集 {min_images} 张图像，当前只有 {saved_images} 张")
        elif key == ord('r'):  # R键重置
            objpoints.clear()
            imgpoints.clear()
            saved_images = 0
            print("已重置所有保存的标定图像")

    cap.release()
    cv2.destroyAllWindows()

    # 执行相机标定
    if saved_images >= 10:  # 至少需要10张图像
        print("正在进行相机标定...")

        # 获取图像尺寸
        img_shape = gray.shape[::-1]

        # 相机标定
        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
            objpoints, imgpoints, img_shape, None, None)

        if ret:
            print("\n=== 标定结果 ===")
            print("相机内参矩阵:")
            print(mtx)
            print(f"\n焦距 (fx, fy): ({mtx[0, 0]:.2f}, {mtx[1, 1]:.2f})")
            print(f"主点 (cx, cy): ({mtx[0, 2]:.2f}, {mtx[1, 2]:.2f})")
            print(f"\n畸变系数: {dist.ravel()}")

            # 计算重投影误差
            total_error = 0
            for i in range(len(objpoints)):
                imgpoints2, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)
                error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
                total_error += error

            mean_error = total_error / len(objpoints)
            print(f"平均重投影误差: {mean_error:.3f} 像素")

            if mean_error < 1.0:
                print("标定质量: 优秀")
            elif mean_error < 2.0:
                print("标定质量: 良好")
            else:
                print("标定质量: 一般，建议重新标定")

            # 保存标定结果
            np.savez('camera_calibration.npz',
                     camera_matrix=mtx,
                     distortion_coefficients=dist,
                     rotation_vectors=rvecs,
                     translation_vectors=tvecs)
            print("\n标定结果已保存到 'camera_calibration.npz'")

            return mtx, dist
        else:
            print("标定失败！请检查输入图像质量")
    else:
        print(f"图像数量不足，无法进行标定。当前: {saved_images} 张，需要至少: 10 张")

    return None, None


def load_calibration(filename='camera_calibration.npz'):
    """加载已保存的标定结果"""
    try:
        data = np.load(filename)
        mtx = data['camera_matrix']
        dist = data['distortion_coefficients']
        print("标定参数加载成功")
        return mtx, dist
    except FileNotFoundError:
        print(f"未找到标定文件: {filename}")
        return None, None


def test_calibration():
    """测试标定结果 - 实时去畸变"""
    mtx, dist = load_calibration()
    if mtx is None:
        print("请先进行相机标定")
        return

    cap = cv2.VideoCapture(0)

    print("=== 标定测试 ===")
    print("按 ESC 退出测试")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]

        # 获取最优相机矩阵
        newcameramtx, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), 1, (w, h))

        # 去畸变
        undistorted = cv2.undistort(frame, mtx, dist, None, newcameramtx)

        # 裁剪图像
        x, y, w_roi, h_roi = roi
        undistorted = undistorted[y:y + h_roi, x:x + w_roi]

        # 显示对比
        combined = np.hstack((cv2.resize(frame, (320, 240)),
                              cv2.resize(undistorted, (320, 240))))
        cv2.putText(combined, "Original", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(combined, "Undistorted", (330, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow('Calibration Test', combined)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC退出
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    print("选择操作:")
    print("1. 进行相机标定")
    print("2. 测试已有标定结果")

    choice = input("请输入选择 (1/2): ")

    if choice == '1':
        mtx, dist = camera_calibration_live()
    elif choice == '2':
        test_calibration()
    else:
        print("无效选择")