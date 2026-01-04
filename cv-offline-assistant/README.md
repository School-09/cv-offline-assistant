### **Lớp**: 24CTT1
### **MSSV**: 24120481
### **Họ và tên**: Đặng Nhật Trường

---

# **Demo Chương Trình Offline CV Assistant**

## **Lệnh chạy chương trình**

```bash
$ pip install ollama streamlit # cài streamlit nếu chưa có
$ streamlit run app.py
```

## **Demo 1**: DEBUG LỖI TRAINING

### **Tình huống**

Bạn đang train một mạng CNN đơn giản nhưng code bị lỗi lệch kích thước (Shape mismatch)

### **Thực hiện**

- Bước 1: Chọn chế độ trên Sidebar: "**Phân tích lỗi (Debug)**". (điều chỉnh temperature nếu bạn muốn)

- Bước 2: Copy đoạn log lỗi giả lập sau vào ô chat:

```
I am building a CNN using PyTorch for MNIST classification.
I got this error when running the model:
"RuntimeError: mat1 and mat2 shapes cannot be multiplied (64x1024 and 512x10)"

My first Fully Connected layer is: self.fc1 = nn.Linear(512, 10)
Can you explain why this error happens and give me the fix?
```

- Bước 3: Chọn *[Phân tích ngay]*

### **Kết quả**

```
Error Explanation

The error occurs because the shape of two matrices (mat1 and mat2) cannot be multiplied together when their shapes are incompatible.

In your case, the fully connected layer self.fc1 = nn.Linear(512, 10) is trying to perform a matrix multiplication between the input features (shape (64, 512)) and the weight tensor (shape (512, 10)).

The shape of mat2 in this case is indeed (512, 10), which matches the expected output dimensions. However, the shape of mat1 is (64, 1024), not (64, 512).

This mismatch indicates that your input features are more than 512 dimensions and have a different structure compared to what was anticipated by the model architecture.

Fix

The correct fix involves adjusting the input dimensions or reshaping them to match the expected input shape for the first fully connected layer.

Here's an example of how you could modify the code:

import torch
import torch.nn as nn

# Assuming this is your CNN architecture
class MyCNN(nn.Module):
    def __init__(self):
        super(MyCNN, self).__init__()
        # ...

        # Modify the input shape
        self.fc1 = nn.Linear(1280, 10)  # changed from 512 to 1280

# Now you can use this architecture with your data
model = MyCNN()
input_shape = (1, 28, 28, 1)  # MNIST dataset has a spatial dimension of 28x28
# Assuming you're passing input data through the first convolutional layer before feeding it into the fully connected layers
output_shape = model.conv2d(1, 10, kernel_size=5).output.shape[1:]  # Calculate the output shape of the convolutional layer
input_features = output_shape[-1] * output_shape[0] * output_shape[2]  # Reshape and flatten input data before feeding it into the first fully connected layer

x = torch.randn(1, 28, 28, 1)  # example input data
# Assuming you have a batch size of 64 (64, 28, 28, 1)
input_features = x.view(x.size(0), -1)  # Reshape the input features to fit the shape expected by the first fully connected layer

output = model.fc1(input_features)

Alternatively, consider checking if your data is being passed through a convolutional layer before feeding it into the fully connected layers.

If you are using ReLU or similar activation functions in your CNN architecture, be aware that the feature maps produced by the last convolutional layer will have multiple channels (in this case 10), and thus the first fully connected layer needs to take these channels into account.
```

## **Demo 2**: GỢI Ý KIẾN TRÚC MODEL

### **Tình huống**:

Bạn có một bài toán cụ thể nhưng ít dữ liệu, cần tư vấn chọn model.

### **Thực hiện**:

- Bước 1: Chọn chế độ trên Sidebar: "**Gợi ý kiến trúc Model**". (điều chỉnh temperature nếu bạn muốn)

- Bước 2: Nhập yêu cầu sau:

```
I need to build a system to detect "cracks" on concrete walls using images taken from a drone.
Constraints:
1. Dataset is small (only 200 labeled images).
2. Real-time inference is preferred but not mandatory.

Which model architecture should I use? Should I train from scratch?
```

- Bước 3: Chọn *[Phân tích ngay]*

### **Kết quả**

```
Detecting Cracks in Concrete Walls from Drone Images

Given your constraints, I'll recommend a suitable architecture for detecting cracks on concrete walls from drone images.

Dataset Size and Constraints With only 200 labeled images, the dataset is relatively small. Real-time inference isn't mandatory, so we can prioritize performance and efficiency.

Model Architecture Suggestions

YOLO (You Only Look Once): A popular choice for object detection tasks, YOLO is well-suited for small datasets like yours. It's a single-stage detector that doesn't require object proposal or feature extraction, making it efficient and fast.
RetinaNet: Another single-stage detector, RetinaNet is a more advanced version of YOLO. It uses anchor boxes to improve detection accuracy and supports both single-class (cracks) and multi-class (including background) detection.
Both YOLO and RetinaNet have excellent performance on small datasets and can handle real-time inference with relatively efficient GPU hardware.

Additional Considerations

Since your dataset is small, I'll suggest training from scratch to fine-tune the model for concrete wall crack detection. This will allow you to adapt the model to your specific use case.
If possible, try to collect a diverse set of images (e.g., with varying lighting conditions, angles, and occlusions) to increase the effectiveness of the trained model.
SOTA Model Comparison Here's a brief comparison of YOLO, RetinaNet, and other SOTA models for object detection:

Model	Inference Time (FPS)	Detection Accuracy
YOLOv3-Tiny	100-150 FPS	~80%
RetinaNet-FPN	50-70 FPS	~85%
EfficientDet-D0	40-60 FPS	~90%
Swin-LANet	30-50 FPS	~92%
For a small dataset and real-time inference, I'd recommend either YOLOv3-Tiny or RetinaNet-FPN.

Training from Scratch

To train from scratch, use the following:

Datasets: OpenImage-12k (for concrete wall images) and COCO (for object detection)
Model Architecture: YOLOv3-Tiny or RetinaNet-FPN
Training Settings:
Batch size: 8-16
Learning rate: 1e-4 - 5e-4
GPU hardware: NVIDIA GeForce RTX 3080 or similar
You can use PyTorch, TensorFlow, or MMDetection (a popular Python framework) to implement and train the model.

Let me know if you need more specific guidance on training the model or have any further questions!
```

## **Demo 3**: GIẢI THÍCH KHÁI NIỆM & VIẾT CODE

### **Tình huống**:

Bạn quên cách tính chỉ số IoU (Intersection over Union) trong Object Detection.

### **Thực hiện**:

- Bước 1: Chọn chế độ trên Sidebar: "**Giải thích khái niệm CV**".

- Bước 2: Nhập yêu cầu:

```
Explain the concept of IoU (Intersection over Union) in Object Detection.
Please write a Python function using numpy to calculate IoU between two bounding boxes: boxA and boxB.
```

- Bước 3: Chọn *[Phân tích ngay]*

### **Kết quả**

```
Understanding Intersection over Union (IoU) in Object Detection

In object detection, Intersection over Union (IoU), also known as Jaccard similarity or Intersection and Union ratio, is a measure of how much an object's bounding box intersects with another object's bounding box. It's used to evaluate the overlap between two objects.

IoU is calculated as follows:

Find the intersection area (i) of the two boxes.
Find the union area (u) of the two boxes, which is the sum of their individual areas minus the intersection area.
Calculate IoU using the formula: IoU = i / u
Mathematically, if x1, y1 are the coordinates of box A's top-left corner, and x2, y2 are the coordinates of box B's top-left corner, then:

The area of box A is (x2 - x1) * (y2 - y1)
The area of box B is (x2 - x0) * (y2 - y1) where (x0, y0) are the coordinates of box A's bottom-right corner.
The intersection area (i) can be found by considering the overlap in the x and y directions separately.
The union area (u) can be calculated as the sum of their individual areas minus the intersection area.
Python Function to Calculate IoU

Here is a Python function using NumPy that calculates IoU between two bounding boxes:

import numpy as np

def calculate_iou(boxA, boxB):
    """
    Calculate Intersection over Union (IoU) between two bounding boxes.

    Parameters:
    boxA (numpy.array): [x1, y1, x2, y2] coordinates of the first box in ascending order.
    boxB (numpy.array): [x1, y1, x2, y2] coordinates of the second box in ascending order.

    Returns:
    iou (float): Intersection over Union value between 0 and 1.
    """
    # unpack box coordinates
    x1_a, y1_a, x2_a, y2_a = boxA
    x1_b, y1_b, x2_b, y2_b = boxB

    # calculate intersection area
    i_x = max(0, min(x2_a, x2_b) - max(x1_a, x1_b))
    i_y = max(0, min(y2_a, y2_b) - max(y1_a, y1_b))
    i = i_x * i_y

    # calculate union area
    A = (x2_a - x1_a) * (y2_a - y1_a)
    B = (x2_b - x1_b) * (y2_b - y1_b)
    u = A + B - i

    # calculate IoU
    if u == 0:
        return 0
    else:
        return i / u

# Example usage
boxA = np.array([10, 10, 20, 20])  # [x1, y1, x2, y2]
boxB = np.array([15, 15, 25, 25])
iou_value = calculate_iou(boxA, boxB)
print(f"IoU: {iou_value}")

This function calculates IoU by first finding the intersection area (i) and union area (u), then returning their ratio. Note that if the union area is zero (i.e., the two boxes have no overlap), the IoU value will be 0, indicating perfect separation between the two objects.
```