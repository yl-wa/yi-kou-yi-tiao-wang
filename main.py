#               信用卡号码识别2

##————————————————图像的预处理————————————————————

#=================== 图像读取 ===================
import matplotlib.pyplot as plt
import os
#import tensorflow as tf
import cv2
import numpy as np
card_img = cv2.imread("credit_card2.jpg")
if card_img is None:
    raise ValueError("图像路径错误或文件不存在，请检查路径！")
cv2.imshow("card_img", card_img)
cv2.waitKey(200)
cv2.destroyAllWindows()

#=================== 灰度化 ===================
card_gray = cv2.cvtColor(card_img, cv2.COLOR_BGR2GRAY)

#=================== CLAHE对比度增强 ===================
clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(20,20))
card_clahe = clahe.apply(card_gray)

#=================== 顶帽 + 黑帽光照增强 ===================
kernel0 = cv2.getStructuringElement(cv2.MORPH_RECT, (13,13))#用于形态学操作所需要的数据元素：创建形态学操作的形状和大小，即一个核函数
tophat = cv2.morphologyEx(card_clahe, cv2.MORPH_TOPHAT, kernel0)#顶帽操作：见形态学操作
blackhat = cv2.morphologyEx(card_clahe, cv2.MORPH_BLACKHAT, kernel0)

# 组合：增强数字与背景对比
enhanced = cv2.add(card_gray, tophat)#增强亮细节：将clahe与顶帽操作相融合人
enhanced = cv2.subtract(enhanced, blackhat)#抑制暗细节：将上一步减去暗细节
cv2.imshow("enhanced", enhanced)
cv2.waitKey(200)
cv2.destroyAllWindows()

#=================== 自适应阈值（适应光照不均）/固定阈值：自适应使图像背景出现两种颜色0/255 ===================
ret,card_bin = cv2.threshold(enhanced,196,255,cv2.THRESH_BINARY)
#card_bin = cv2.adaptiveThreshold(enhanced,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,31,11 )#使用高斯阈值检测，适合非均匀光照，减少C值可以保留更多的细节
cv2.imshow("card_bin", card_bin)
cv2.waitKey(200)

#=================== 增加膨胀和腐蚀操作（闭运算），去除数字上面的暗区 ===================
kernel = np.ones((2,2),np.uint8)
dilation = cv2.dilate(card_bin,kernel,iterations = 1)
erosion = cv2.erode(dilation,kernel,iterations = 1)

#=================== 横向的闭运算：将16位数字连在一起 ===================
kernel1 = cv2.getStructuringElement(cv2.MORPH_RECT, (30,1))
card_connect = cv2.morphologyEx(erosion, cv2.MORPH_CLOSE, kernel1, iterations=2)
cv2.imshow('final', card_connect)
cv2.waitKey(200)
cv2.destroyAllWindows()


##————————————————数字区域定位————————————————————

#=================== 轮廓检测 ===================
contours_info = cv2.findContours(card_connect, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)#提取轮廓保存至con_info;下文需要用到轮廓左上角的坐标，使用simple即可，加快计算速率
contours = contours_info[-2]#轮廓坐标
hierarchy = contours_info[-1]
card_with_contours = card_img.copy()
digit_region = None
h_img, w_img = card_img.shape[:2]

#=================== 筛选数字区域 ===================
for c in contours:#c是一个点集（numpy array),表示封闭曲线，对应到contours提取的轮廓
    x, y, w, h = cv2.boundingRect(c)#返回一个矩形，计算轮廓C的最小外界矩形，xy表示外接矩形的左上角坐标（轮廓的左上角为坐标原点），wh代表长宽（像素），
    aspect_ratio = w / float(h)#轮廓的宽高比
    area = w * h#面积
    is_in_lower_part = (y > h_img * 0.5) # 数字多在下半区域

    if 15< aspect_ratio < 20 and 5000 < area < 10000 and is_in_lower_part:
        digit_region = (x, y, w, h)
        cv2.rectangle(card_with_contours, (x, y), (x+w, y+h), (0, 255, 0), 2)
cv2.imshow('xixi', card_with_contours)
cv2.waitKey(200)
cv2.destroyAllWindows()

#=================== ROI提取 ===================
if digit_region is None:
    print("未检测到数字区域，请调整参数或观察中间结果！")
else:
    # digit_roi = card_bin[y:y+h, x:x+w+1]#numpy数组切片，直接提取出轮廓
    x, y, w, h = digit_region#数字区域外界矩形，四个参数
    # 间接提取1.边缘扩散像素
    extend_pixel = 8  # 可根据数字边缘裁剪程度微调，保证数字不在边缘上，避免因轮廓定位过紧导致数字边缘被裁剪
    # 2. 计算扩展后的坐标（确保不超出图像边界，避免数组越界）
    x_start = max(0, x - extend_pixel)  # 左边界：最小不小于0
    y_start = max(0, y - extend_pixel)  # 上边界：最小为0
    x_end = min(x + w + extend_pixel, w_img)  # 右边界：最大为图像宽度
    y_end = min(y + h + extend_pixel, h_img)  # 下边界：最大为图像高度

    # 3. 提取扩展后的ROI
    digit_roi = card_bin[y_start:y_end, x_start:x_end]
    cv2.imshow("ROI", digit_roi)
    cv2.waitKey(200)
    cv2.destroyAllWindows()

##———————————————— 模板匹配 ————————————————————

#=================== ROI数字分割（非等份：垂直投影法，确定字符边界） ===================
kernel2 = np.ones((1,1),np.uint8)
card_open = cv2.morphologyEx(digit_roi,cv2.MORPH_OPEN,kernel2)# 开运算，去除小噪声
# 计算垂直投影，统计每一列的像素值
h_roi, w_roi = digit_roi.shape  # 获取ROI的高和宽,表示返回值是h.w。与获取轮廓的方式不同
vertical_projection = np.zeros(w_roi, dtype=int)  ## 创建一个长度为w_roi的全零数组，储存每列的像素值。初始化投影数组（长度=ROI宽度）
for col in range(w_roi):
    # 统计第col列中值为255的像素数量
    vertical_projection[col] = np.sum(card_open[:, col] == 255)  ## card_open[:,col]:取出card_open 里面的第col列，并判断是不是白色；返回布尔数组
    # np.sum()对布尔数组求和，存入数组vertical_projection
plt.figure(figsize=(10, 2))
plt.plot( range(w_roi),vertical_projection)  # 横轴为列索引，纵轴为像素和
plt.title("Vertical Projection")
plt.show()

#=================== 确定数字分割边界 ===================
# 信用卡数字是横向排列的，且数字之间存在间隔。垂直投影结果中，数字所在列的像素和（白色像素数）较高，数字间隔列的像素和较低（接近 0）。这段代码的本质是：通过寻找 “像素和低的间隔列” 作为分割线，从而定位每个数字的左右边界。
# 设定阈值：低于该值的列视为数字间的间隔（可根据实际图像调整）
threshold = 0  # 若列像素和 < threshold，则认为是间隔。上述处理的二值图像效果较好，所以阈值为0
segments = []  # 存储每个数字的[左边界, 右边界]
start = None   # 临时变量，记录当前col所在的位置
for col in range(w_roi):
    if vertical_projection[col] > threshold:
        # 找到数字区域的起始列
        if start is None:
            start = col
    else:
        # 找到数字的结束列（间隔开始）
        if start is not None:
            segments.append((start, col))# 记录边界
            start = None
#当遇到一列的像素和 > 阈值时：如果还没开始记录某个数字（start = None），就把当前列标记为 “这个数字的起始列”（start = col）。
#当遇到一列的像素和 ≤ 阈值时：如果已经开始记录某个数字（start != None），就把当前列的前一列标记为 “这个数字的结束列”，并将这一段（start到end）加入 “分割段列表”，然后重置start = None，准备找下一个数字。
#遍历到图像最右侧时，可能最后一个数字的 “结束列” 后面没有 “间隔列”（直接到了图像边缘）。这时候如果还在记录某个数字（start != None），就把图像的最右列作为这个数字的结束列（end = w_roi），并加入分割段列表。
# 处理最后一个数字（若ROI末尾是数字，需手动结束）
if start is not None:
    segments.append((start, w_roi))

# 检测：筛选合理的数字宽度（信用卡数字宽度通常相近，过滤过窄/过宽干扰区域）
valid_segments = []
for (s, e) in segments:
    width = e - s    #s是某个分割区域的 “左边界列索引”，e是 “右边界列索引”（来自垂直投影的初步分割结果）。
    if 5 < width < 30:  # 可根据实际ROI尺寸调整
        valid_segments.append((s, e))
# 确保分割出16个数字（信用卡通常16位，若数量不对，需调整阈值或检查预处理）
print(f"分割出的数字数量：{len(valid_segments)}")
if len(valid_segments) != 16:
    print("警告：数字分割数量不符，请调整阈值或检查预处理步骤！")

# =================== 分割ROI图像，对16张号码进行处理归一化 ===================
## 对分割出的 16 个数字区域进行精细化处理，包括精准裁剪、边缘扩展、尺寸归一化和居中对齐，最终得到统一规格的数字图像（便于后续模板匹配
digit_images = []  # 存储单个数字图像
extend_pixel = 1  # 保留的边缘空白像素数（可根据需求调整，建议2~4）
target_size = (20, 30)  # 目标尺寸（宽，高）

for (s, e) in valid_segments:
    # 1. 裁剪原始数字区域
    digit = card_open[:, s:e]

    # 2. 定位数字的有效像素范围（非零区域）
    rows = np.any(digit != 0, axis=1)
    cols = np.any(digit != 0, axis=0)

    if np.sum(rows) == 0 or np.sum(cols) == 0:
        print("警告：检测到空数字区域，跳过该分割！")
        continue

    # 3. 确定有效区域的边界
    row_min, row_max = np.where(rows)[0][[0, -1]]
    col_min, col_max = np.where(cols)[0][[0, -1]]

    # 4. 扩展边缘，保留extend_pixel像素的空白
    row_min = max(0, row_min - extend_pixel)
    row_max = min(digit.shape[0] - 1, row_max + extend_pixel)

    col_min = max(0, col_min - extend_pixel)
    col_max = min(digit.shape[1] - 1, col_max + extend_pixel)

    # 5. 裁剪扩展后的区域
    digit_cropped = digit[row_min:row_max + 1, col_min:col_max + 1]

    # 6. 调整到目标尺寸并居中对齐
    digit_resized = np.zeros((target_size[1], target_size[0]), dtype=np.uint8)  # CV2尺寸是“高×宽”
    h, w = digit_cropped.shape
    x = (target_size[0] - w) // 2  # 水平居中
    y = (target_size[1] - h) // 2  # 垂直居中
    digit_resized[y:y + h, x:x + w] = digit_cropped

    digit_images.append(digit_resized)
    # 调试：显示处理后的数字
    cv2.imshow(f"digit_{len(digit_images)}", digit_resized)
    cv2.waitKey(200)
cv2.destroyAllWindows()

#=================== 执行模板匹配 ===================
# 步骤1：加载0-9的标准模板
templates = []
template_labels = []  # 存储模板对应的数字（0-9）

for num in range(10):
    # 读取模板图像（灰度模式）
    template_path = f"digits_template/{num}.png"
    template = cv2.imread(template_path, 0)
    if template is None:
        raise FileNotFoundError(f"模板文件 {template_path} 不存在，请检查路径！")
    # 确保模板尺寸为20x30（与预处理数字一致）
    template = cv2.resize(template, (20, 30))
    templates.append(template)
    template_labels.append(num)

# 步骤2：定义匹配方法（推荐归一化相关系数匹配，抗干扰性强）
match_method = cv2.TM_CCOEFF_NORMED  # 匹配结果范围[-1, 1]，越接近1相似度越高

# 步骤3：遍历每个预处理后的数字，执行匹配
credit_card_number = []  # 存储最终识别的卡号

for digit_img in digit_images:
    max_similarity = -1  # 初始化最大相似度（低于匹配方法的最小值）
    best_match_num = -1  # 初始化最佳匹配数字

    # 与每个模板逐一匹配
    for idx, template in enumerate(templates):
        # 执行模板匹配
        result = cv2.matchTemplate(digit_img, template, match_method)
        # 获取当前匹配的最大相似度（因为单通道单目标，只有一个匹配结果）
        similarity = result[0][0]

        # 更新最佳匹配
        if similarity > max_similarity:
            max_similarity = similarity
            best_match_num = template_labels[idx]

    # 将最佳匹配数字加入卡号列表（可添加相似度阈值过滤错误匹配）
    if max_similarity < 0.6:  # 相似度低于0.6视为匹配失败（可调整阈值）
        print(f"警告：某个数字匹配度低（相似度：{max_similarity:.2f}），可能识别错误！")
    credit_card_number.append(str(best_match_num))

# 步骤4：整合16位卡号并输出
card_number_str = "".join(credit_card_number)
print(f"识别到的信用卡卡号：{card_number_str}")

#=================== 结果分析 ===================
# 在原始图像的数字区域上方绘制识别结果
card_result = card_img.copy()
x, y, w, h = digit_region  # 数字区域的坐标（之前定位得到）
text_position = (x, y - 20)  # 文本位置（数字区域上方20像素）

# 绘制卡号文本（绿色字体，加粗）
cv2.putText(
    card_result,
    f"{card_number_str}",
    text_position,
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,  # 字体大小
    (0, 255, 0),  # 绿色
    2  # 字体粗细
)

# 显示结果图像
cv2.imshow("Credit Card Recognition Result", card_result)
cv2.waitKey(0)
cv2.destroyAllWindows()
#ultralytics