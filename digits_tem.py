import cv2
import numpy as np
import os

# 1. 创建保存模板的文件夹
save_dir = "digits_template"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)
    print(f"已创建文件夹：{save_dir}")

# 2. 读取图像并检查
img_path = "digits_template.jpg"
img = cv2.imread(img_path)
if img is None:
    print(f"错误：无法读取图像，路径：{img_path}")
    exit()

# 3. 预处理（减少背景干扰）
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
# 二值化：尽量压缩背景，保留数字主体（阈值可根据图像微调）
_, binary = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)  # 数字为白，背景为黑

# 4. 参数设置（最小化背景）
digit_images = []
extend_pixel = 11
# 数字自身边缘最小留白（仅1像素，避免裁剪）
target_size = (20, 30)  # 目标尺寸
num_digits = 10

# 5. 分割范围（精准分割，减少原始背景引入）
img_width = binary.shape[1]
digit_width = img_width // num_digits
# 分割范围尽量紧凑（只留1像素缓冲）
valid_segments = [
    (max(0, i * digit_width - 1), min(img_width, (i + 1) * digit_width + 1))
    for i in range(num_digits)
]

# 6. 处理每个数字（核心：最小化背景，数字占比最大化）
for idx, (s, e) in enumerate(valid_segments, 1):
    # 裁剪原始数字区域（尽量紧凑）
    digit = binary[:, s:e]

    # 定位有效像素（严格筛选数字区域，减少背景）
    rows = np.any(digit != 0, axis=1)  # 仅保留有数字像素的行
    cols = np.any(digit != 0, axis=0)  # 仅保留有数字像素的列
    if not np.any(rows) or not np.any(cols):
        print(f"警告：第{idx}个数字区域为空，跳过！")
        continue

    # 有效区域边界（紧贴数字，仅留最小边缘）
    row_min, row_max = np.where(rows)[0][[0, -1]]
    col_min, col_max = np.where(cols)[0][[0, -1]]
    # 边缘扩展到最小（仅1像素，避免过度留白）
    row_min = max(0, row_min - extend_pixel)
    row_max = min(digit.shape[0] - 1, row_max + extend_pixel)
    col_min = max(0, col_min - extend_pixel)
    col_max = min(digit.shape[1] - 1, col_max + extend_pixel)

    # 裁剪：尽可能贴近数字主体
    digit_cropped = digit[row_min:row_max + 1, col_min:col_max + 1]
    h, w = digit_cropped.shape

    # 缩放逻辑：数字尽可能充满目标尺寸（仅超过时缩小，不主动缩小）
    # 计算缩放比例（以目标尺寸为基准，不预留额外背景）
    scale_w = target_size[0] / w  # 宽度方向：目标宽/实际宽
    scale_h = target_size[1] / h  # 高度方向：目标高/实际高
    scale = min(scale_w, scale_h)  # 取较小比例（确保不超过目标尺寸）

    # 缩放：仅当数字大于目标尺寸时缩小，否则保持原大小（充满更多空间）
    if scale < 1:
        new_w = int(w * scale)
        new_h = int(h * scale)
        digit_scaled = cv2.resize(digit_cropped, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        digit_scaled = digit_cropped  # 小于目标尺寸时不缩放，直接使用（占满更多空间）

    # 归一化：居中放置，背景仅为数字未覆盖的区域（最小化）
    digit_resized = np.zeros((target_size[1], target_size[0]), dtype=np.uint8)
    scaled_h, scaled_w = digit_scaled.shape

    # 居中对齐（数字越大，周围背景越少）
    x = (target_size[0] - scaled_w) // 2
    y = (target_size[1] - scaled_h) // 2
    digit_resized[y:y + scaled_h, x:x + scaled_w] = digit_scaled

    digit_images.append(digit_resized)
    cv2.imshow(f"数字{idx}（最小背景）", digit_resized)
    cv2.waitKey(0)

# 7. 保存图像
for i in range(min(len(digit_images), 10)):
    save_path = os.path.join(save_dir, f"{i}.png")
    cv2.imwrite(save_path, digit_images[i])
    print(f"已保存：{save_path}")

cv2.destroyAllWindows()