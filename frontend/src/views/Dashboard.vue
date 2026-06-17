<template>
  <div class="dashboard">
    <el-row :gutter="20" class="stat-cards">
      <el-col :span="6">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-content">
            <div class="stat-icon" style="background: rgba(64, 158, 255, 0.1)">
              <el-icon size="32" color="#409eff"><Food /></el-icon>
            </div>
            <div class="stat-info">
              <div class="stat-value">{{ classCount }}</div>
              <div class="stat-label">食材类别</div>
            </div>
          </div>
        </el-card>
      </el-col>
      <el-col :span="6">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-content">
            <div class="stat-icon" style="background: rgba(103, 194, 58, 0.1)">
              <el-icon size="32" color="#67c23a"><CircleCheck /></el-icon>
            </div>
            <div class="stat-info">
              <div class="stat-value" :style="{ color: modelLoaded ? '#67c23a' : '#f56c6c' }">
                {{ modelLoaded ? '已加载' : '未加载' }}
              </div>
              <div class="stat-label">模型状态</div>
            </div>
          </div>
        </el-card>
      </el-col>
      <el-col :span="6">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-content">
            <div class="stat-icon" style="background: rgba(230, 162, 60, 0.1)">
              <el-icon size="32" color="#e6a23c"><Timer /></el-icon>
            </div>
            <div class="stat-info">
              <div class="stat-value">{{ avgTime }}ms</div>
              <div class="stat-label">平均响应时间</div>
            </div>
          </div>
        </el-card>
      </el-col>
      <el-col :span="6">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-content">
            <div class="stat-icon" style="background: rgba(245, 108, 108, 0.1)">
              <el-icon size="32" color="#f56c6c"><TrendCharts /></el-icon>
            </div>
            <div class="stat-info">
              <div class="stat-value">{{ fps }}</div>
              <div class="stat-label">FPS</div>
            </div>
          </div>
        </el-card>
      </el-col>
    </el-row>

    <el-row :gutter="20" style="margin-top: 20px">
      <el-col :span="14">
        <el-card shadow="hover">
          <template #header>
            <span class="card-title">模型架构概览</span>
          </template>
          <div class="architecture-flow">
            <div class="arch-section">
              <div class="arch-label">主干网络</div>
              <div class="arch-block backbone">EfficientNet-B2</div>
            </div>
            <div class="arch-arrow">→</div>
            <div class="arch-section">
              <div class="arch-label">注意力机制</div>
              <div class="arch-block attention">
                <div>CBAM</div>
                <div class="arch-sub">通道 + 空间注意力</div>
              </div>
            </div>
            <div class="arch-arrow">→</div>
            <div class="arch-section">
              <div class="arch-label">特征增强</div>
              <div class="arch-block transformer">Swin Transformer</div>
            </div>
            <div class="arch-arrow">→</div>
            <div class="arch-section">
              <div class="arch-label">特征融合</div>
              <div class="arch-block neck">CSPPAN</div>
            </div>
            <div class="arch-arrow">→</div>
            <div class="arch-section">
              <div class="arch-label">检测头</div>
              <div class="arch-block head">Detect Head</div>
            </div>
          </div>
          <div class="loss-info">
            <el-tag type="success">FoodDetectionLoss</el-tag>
            <span class="loss-desc">CIoU + BCE + DFL + Feature Alignment 多元联合损失</span>
          </div>
        </el-card>
      </el-col>
      <el-col :span="10">
        <el-card shadow="hover">
          <template #header>
            <span class="card-title">模型信息</span>
          </template>
          <el-descriptions :column="1" border size="small">
            <el-descriptions-item label="权重文件">
              <el-text type="info" size="small" truncated>{{ weightsPath }}</el-text>
            </el-descriptions-item>
            <el-descriptions-item label="类别数">
              <el-tag type="primary">{{ classCount }}</el-tag>
            </el-descriptions-item>
            <el-descriptions-item label="置信度阈值">
              {{ confThreshold }}
            </el-descriptions-item>
            <el-descriptions-item label="IoU阈值">
              {{ iouThreshold }}
            </el-descriptions-item>
          </el-descriptions>
        </el-card>
      </el-col>
    </el-row>

    <el-row :gutter="20" style="margin-top: 20px">
      <el-col :span="24">
        <el-card shadow="hover">
          <template #header>
            <div class="card-header">
              <span class="card-title">食材类别列表</span>
              <el-tag type="info">{{ foodClasses.length }} 类</el-tag>
            </div>
          </template>
          <div class="class-grid">
            <el-tag
              v-for="(cls, index) in foodClasses"
              :key="cls"
              :type="tagTypes[index % tagTypes.length]"
              class="class-tag"
            >
              {{ cls }}
            </el-tag>
          </div>
        </el-card>
      </el-col>
    </el-row>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import axios from 'axios'

const classCount = ref(0)
const modelLoaded = ref(false)
const weightsPath = ref('N/A')
const confThreshold = ref(0.25)
const iouThreshold = ref(0.45)
const avgTime = ref(0)
const fps = ref(0)
const foodClasses = ref([])

const tagTypes = ['', 'success', 'warning', 'danger', 'info']

onMounted(async () => {
  try {
    const healthResp = await axios.get('/api/health')
    const health = healthResp.data
    modelLoaded.value = health.model_loaded
    classCount.value = health.num_classes || 0
    weightsPath.value = health.weights_path || 'N/A'

    if (health.class_names && health.class_names.length > 0) {
      foodClasses.value = health.class_names
    }
  } catch (err) {
    console.error('Failed to fetch health:', err)
  }

  try {
    const classesResp = await axios.get('/api/classes')
    if (classesResp.data.classes) {
      foodClasses.value = classesResp.data.classes
      classCount.value = classesResp.data.count || classesResp.data.classes.length
    }
  } catch (err) {
    console.error('Failed to fetch classes:', err)
  }
})
</script>

<style scoped>
.dashboard {
  max-width: 1400px;
  margin: 0 auto;
}

.stat-card {
  border-radius: 12px;
}

.stat-content {
  display: flex;
  align-items: center;
  gap: 16px;
}

.stat-icon {
  width: 56px;
  height: 56px;
  border-radius: 12px;
  display: flex;
  align-items: center;
  justify-content: center;
}

.stat-value {
  font-size: 24px;
  font-weight: 700;
  color: #303133;
}

.stat-label {
  font-size: 13px;
  color: #909399;
  margin-top: 4px;
}

.card-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.card-title {
  font-size: 15px;
  font-weight: 600;
}

.architecture-flow {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  padding: 20px 0;
  flex-wrap: wrap;
}

.arch-section {
  text-align: center;
}

.arch-label {
  font-size: 11px;
  color: #909399;
  margin-bottom: 6px;
}

.arch-block {
  padding: 12px 16px;
  border-radius: 8px;
  font-size: 13px;
  font-weight: 600;
  min-width: 100px;
}

.backbone { background: #ecf5ff; color: #409eff; border: 1px solid #b3d8ff; }
.attention { background: #f0f9eb; color: #67c23a; border: 1px solid #c2e7b0; }
.transformer { background: #fdf6ec; color: #e6a23c; border: 1px solid #f5dab1; }
.neck { background: #fef0f0; color: #f56c6c; border: 1px solid #fbc4c4; }
.head { background: #f4f4f5; color: #909399; border: 1px solid #d3d4d6; }

.arch-arrow {
  font-size: 20px;
  color: #c0c4cc;
}

.arch-sub {
  font-size: 10px;
  font-weight: 400;
  color: #999;
  margin-top: 2px;
}

.loss-info {
  display: flex;
  align-items: center;
  gap: 12px;
  justify-content: center;
  padding-top: 12px;
  border-top: 1px solid #ebeef5;
}

.loss-desc {
  font-size: 13px;
  color: #606266;
}

.class-grid {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.class-tag {
  cursor: default;
}
</style>
