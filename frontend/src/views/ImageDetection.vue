<template>
  <div class="image-detection">
    <el-row :gutter="20">
      <el-col :span="16">
        <el-card shadow="hover">
          <template #header>
            <div class="card-header">
              <span class="card-title">图片食材检测</span>
              <el-upload
                ref="uploadRef"
                :auto-upload="false"
                :show-file-list="false"
                accept="image/*"
                :on-change="handleFileChange"
              >
                <el-button type="primary">
                  <el-icon><Upload /></el-icon>
                  选择图片
                </el-button>
              </el-upload>
            </div>
          </template>

          <div class="image-area">
            <div v-if="!imageUrl" class="upload-placeholder" @click="triggerUpload">
              <el-icon size="48" color="#c0c4cc"><Plus /></el-icon>
              <p>点击或拖拽图片到此处</p>
              <p class="hint">支持 JPG、PNG、BMP 等格式</p>
            </div>
            <div v-else class="image-wrapper">
              <img ref="resultImage" :src="resultImageUrl" alt="检测结果" class="result-image" />
              <div v-if="loading" class="loading-overlay">
                <el-icon class="loading-spinner" size="40"><Loading /></el-icon>
                <p>正在检测中...</p>
              </div>
            </div>
          </div>

          <div v-if="imageUrl" class="action-bar">
            <el-button @click="resetDetection">
              <el-icon><RefreshRight /></el-icon>
              重新检测
            </el-button>
            <el-button type="success" @click="downloadResult" :disabled="!resultImageUrl">
              <el-icon><Download /></el-icon>
              下载结果
            </el-button>
          </div>
        </el-card>
      </el-col>

      <el-col :span="8">
        <el-card shadow="hover" class="result-card">
          <template #header>
            <span class="card-title">检测结果</span>
          </template>

          <div v-if="!detectionResult" class="empty-result">
            <el-empty description="请上传图片开始检测" />
          </div>

          <div v-else>
            <el-descriptions :column="2" border size="small">
              <el-descriptions-item label="检测数量">
                <el-tag type="primary">{{ detectionResult.total_count }}</el-tag>
              </el-descriptions-item>
              <el-descriptions-item label="FPS">
                <el-tag type="success">{{ (detectionResult.fps ?? 0).toFixed(1) }}</el-tag>
              </el-descriptions-item>
              <el-descriptions-item label="耗时">
                <el-tag type="warning">{{ (detectionResult.inference_time_ms ?? 0).toFixed(1) }}ms</el-tag>
              </el-descriptions-item>
              <el-descriptions-item label="平均置信度">
                <el-tag :type="(detectionResult.avg_confidence ?? 0) >= 0.7 ? 'success' : 'warning'">
                  {{ ((detectionResult.avg_confidence ?? 0) * 100).toFixed(1) }}%
                </el-tag>
              </el-descriptions-item>
              <el-descriptions-item label="图片尺寸" :span="2">
                {{ detectionResult.image_width }} x {{ detectionResult.image_height }}
              </el-descriptions-item>
            </el-descriptions>

            <div v-if="Object.keys(detectionResult.count_by_class).length > 0" class="count-section">
              <h4>数量统计</h4>
              <div class="count-grid">
                <div
                  v-for="(count, name) in detectionResult.count_by_class"
                  :key="name"
                  class="count-item"
                >
                  <el-badge :value="count" type="primary">
                    <el-tag>{{ name }}</el-tag>
                  </el-badge>
                </div>
              </div>
            </div>

            <div class="detection-list">
              <h4>详细信息</h4>
              <el-table :data="detectionResult.detections" stripe size="small" max-height="400">
                <el-table-column prop="class_name" label="类别" width="80" />
                <el-table-column label="置信度" width="90">
                  <template #default="{ row }">
                    <el-progress
                      :percentage="Math.round(row.confidence * 100)"
                      :color="getConfidenceColor(row.confidence)"
                      :stroke-width="10"
                      :show-text="false"
                    />
                    <span style="font-size: 12px; margin-left: 4px">{{ (row.confidence * 100).toFixed(1) }}%</span>
                  </template>
                </el-table-column>
                <el-table-column label="位置 (x1,y1,x2,y2)">
                  <template #default="{ row }">
                    <span style="font-size: 11px; color: #909399">
                      {{ row.bbox.map(v => Math.round(v)).join(', ') }}
                    </span>
                  </template>
                </el-table-column>
              </el-table>
            </div>
          </div>
        </el-card>
      </el-col>
    </el-row>
  </div>
</template>

<script setup>
import { ref } from 'vue'
import { ElMessage } from 'element-plus'
import axios from 'axios'

const uploadRef = ref(null)
const resultImage = ref(null)
const imageUrl = ref('')
const resultImageUrl = ref('')
const loading = ref(false)
const detectionResult = ref(null)
const selectedFile = ref(null)

const triggerUpload = () => {
  uploadRef.value?.$el?.querySelector('input')?.click()
}

const handleFileChange = (file) => {
  selectedFile.value = file.raw
  imageUrl.value = URL.createObjectURL(file.raw)
  resultImageUrl.value = imageUrl.value
  detectionResult.value = null
  runDetection(file.raw)
}

const runDetection = async (file) => {
  loading.value = true
  const formData = new FormData()
  formData.append('file', file)

  try {
    const [jsonResp, visualResp] = await Promise.all([
      axios.post('/api/detect/image', formData),
      axios.post('/api/detect/image/visual', formData, {
        responseType: 'blob',
      }),
    ])

    detectionResult.value = jsonResp.data
    if (resultImageUrl.value) URL.revokeObjectURL(resultImageUrl.value)
    resultImageUrl.value = URL.createObjectURL(visualResp.data)
    ElMessage.success(`检测完成，共发现 ${jsonResp.data.total_count} 个食材`)
  } catch (err) {
    ElMessage.error('检测失败: ' + (err.response?.data?.detail || err.message))
  } finally {
    loading.value = false
  }
}

const resetDetection = () => {
  if (imageUrl.value) URL.revokeObjectURL(imageUrl.value)
  if (resultImageUrl.value && resultImageUrl.value !== imageUrl.value) URL.revokeObjectURL(resultImageUrl.value)
  imageUrl.value = ''
  resultImageUrl.value = ''
  detectionResult.value = null
  selectedFile.value = null
}

const downloadResult = () => {
  if (!resultImageUrl.value) return
  const link = document.createElement('a')
  link.href = resultImageUrl.value
  link.download = `detection_result_${Date.now()}.jpg`
  link.click()
}

const getConfidenceColor = (confidence) => {
  if (confidence >= 0.8) return '#67c23a'
  if (confidence >= 0.5) return '#e6a23c'
  return '#f56c6c'
}
</script>

<style scoped>
.card-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.card-title {
  font-size: 15px;
  font-weight: 600;
}

.image-area {
  min-height: 400px;
  display: flex;
  align-items: center;
  justify-content: center;
  background: #fafafa;
  border-radius: 8px;
  overflow: hidden;
}

.upload-placeholder {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 60px;
  cursor: pointer;
  color: #909399;
}

.upload-placeholder:hover {
  color: #409eff;
}

.hint {
  font-size: 12px;
  color: #c0c4cc;
  margin-top: 8px;
}

.image-wrapper {
  position: relative;
  width: 100%;
}

.result-image {
  width: 100%;
  max-height: 500px;
  object-fit: contain;
}

.loading-overlay {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  background: rgba(255, 255, 255, 0.8);
}

.loading-spinner {
  animation: spin 1s linear infinite;
}

@keyframes spin {
  from { transform: rotate(0deg); }
  to { transform: rotate(360deg); }
}

.action-bar {
  display: flex;
  justify-content: center;
  gap: 16px;
  margin-top: 16px;
}

.result-card {
  height: 100%;
}

.count-section {
  margin-top: 16px;
}

.count-section h4 {
  font-size: 14px;
  color: #303133;
  margin-bottom: 10px;
}

.count-grid {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 16px;
}

.count-item {
  cursor: default;
}

.detection-list {
  margin-top: 16px;
}

.detection-list h4 {
  font-size: 14px;
  color: #303133;
  margin-bottom: 10px;
}
</style>
