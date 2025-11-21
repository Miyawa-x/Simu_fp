import numpy as np
import matplotlib.pyplot as plt

# 参数设置（经典斑点模式）
Du = 0.16      # U的扩散系数
Dv = 0.08      # V的扩散系数（注意：这里 Du > Dv？其实 Gray-Scott 中常设 Du > Dv，
               # 但整体仍满足“抑制剂扩散更快”的精神，因反应项起关键作用）
F = 0.035      # feed rate
k = 0.062      # kill rate

size = 200     # 网格大小 (200x200)
dt = 1.0       # 时间步长
steps = 5000   # 总迭代步数

# 初始化浓度场
u = np.ones((size, size))
v = np.zeros((size, size))

# 在中心加一点扰动（模拟随机噪声）
mid = size // 2
u[mid-10:mid+10, mid-10:mid+10] = 0.5
v[mid-10:mid+10, mid-10:mid+10] = 0.25

# 创建拉普拉斯卷积核（5点 stencil）
laplacian = np.array([[0, 1, 0],
                      [1, -4, 1],
                      [0, 1, 0]])

# 预分配临时数组
def laplace(arr):
    # 使用卷积近似 ∇²
    from scipy.ndimage import convolve
    return convolve(arr, laplacian, mode='wrap')

# 如果不想装 scipy，可用手动边界处理（略慢），这里我们假设你有 scipy
from scipy.ndimage import convolve

# 主循环
for step in range(steps):
    Lu = convolve(u, laplacian, mode='wrap')
    Lv = convolve(v, laplacian, mode='wrap')
    
    uv2 = u * v**2
    
    u += dt * (Du * Lu - uv2 + F * (1 - u))
    v += dt * (Dv * Lv + uv2 - (F + k) * v)
    
    # 每500步显示一次（可选）
    if step % 1000 == 0:
        print(f"Step {step}")

# 显示结果
plt.figure(figsize=(6, 6))
plt.imshow(u, cmap='viridis', origin='lower')
plt.colorbar(label='Concentration of U')
plt.title('Turing Pattern (Gray-Scott Model)')
plt.axis('off')
plt.tight_layout()
plt.show()