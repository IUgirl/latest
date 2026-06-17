<template>
  <div class="camera-detection">
    <el-row :gutter="20">
      <el-col :span="16">
        <el-card shadow="hover">
          <template #header>
            <div class="card-header">
              <span class="card-title">实时摄像头检测</span>
              <div class="camera-controls">
                <el-button
                  v-if="!cameraActive"
                  type="primary"
                  @click="startCamera"
                >
                  <el-icon><VideoCamera /></el-icon>
                  开启摄像头
                </el-button>
                <el-button
                  v-else
                  type="danger"
                  @click="stopCamera"
                >
                  <el-icon><VideoPause /></el-icon>
                  关闭摄像头
                </el-button>
              </div>
            </div>
          </template>

          <div class="camera-area">
            <div v-if="!cameraActive" class="camera-placeholder">
              <el-icon size="48" color="#c0c4cc"><Camera /></el-icon>
              <p>点击上方按钮开启摄像头</p>
              <p class="hint">请确保浏览器已授权摄像头权限</p>
            </div>
            <div v-else class="camera-feed">
              <video ref="videoElement" autoplay muted class="camera-video" />
              <canvas ref="canvasElement" class="detection-canvas" />
              <div class="latency-badge">
                <el-tag type="success" size="small">延迟: {{ latency }}ms</el-tag>
                <el-tag type="info" size="small">FPS: {{ fps }}</el-tag>
                <el-tag :type="avgConf >= 0.7 ? 'success' : 'warning'" size="small">置信度: {{ (avgConf * 100).toFixed(0) }}%</el-tag>
              </div>
            </div>
          </div>

          <div v-if="cameraActive" class="camera-info">
            <el-row :gutter="16">
              <el-col :span="6">
                <div class="info-item">
                  <span class="info-label">当前检测数</span>
                  <span class="info-value">{{ currentDetections }}</span>
                </div>
              </el-col>
              <el-col :span="6">
                <div class="info-item">
                  <span class="info-label">平均延迟</span>
                  <span class="info-value">{{ avgLatency }}ms</span>
                </div>
              </el-col>
              <el-col :span="6">
                <div class="info-item">
                  <span class="info-label">平均置信度</span>
                  <span class="info-value">{{ (avgConf * 100).toFixed(0) }}%</span>
                </div>
              </el-col>
              <el-col :span="6">
                <div class="info-item">
                  <span class="info-label">总检测帧数</span>
                  <span class="info-value">{{ totalFrames }}</span>
                </div>
              </el-col>
            </el-row>
          </div>
        </el-card>
      </el-col>

      <el-col :span="8">
        <el-card shadow="hover" class="result-card">
          <template #header>
            <span class="card-title">实时检测结果</span>
          </template>

          <div v-if="!cameraActive && latestResult === null">
            <el-empty description="开启摄像头后显示检测结果" />
          </div>

          <div v-else-if="latestResult">
            <el-descriptions :column="1" border size="small">
              <el-descriptions-item label="当前检测数">
                <el-tag type="primary">{{ latestResult.total_count }}</el-tag>
              </el-descriptions-item>
              <el-descriptions-item label="推理耗时">
                <el-tag :type="latestResult.inference_time_ms < 300 ? 'success' : 'warning'">
                  {{ latestResult.inference_time_ms.toFixed(1) }}ms
                </el-tag>
              </el-descriptions-item>
            </el-descriptions>

            <div v-if="Object.keys(latestResult.count_by_class || {}).length > 0" class="count-section">
              <h4>食材统计</h4>
              <div class="count-grid">
                <div
                  v-for="(count, name) in latestResult.count_by_class"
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
              <h4>检测详情</h4>
              <el-table :data="latestResult.detections || []" stripe size="small" max-height="350">
                <el-table-column prop="class_name" label="类别" width="70" />
                <el-table-column label="置信度" width="80">
                  <template #default="{ row }">
                    <span :style="{ color: row.confidence >= 0.7 ? '#67c23a' : '#e6a23c' }">
                      {{ (row.confidence * 100).toFixed(1) }}%
                    </span>
                  </template>
                </el-table-column>
              </el-table>
            </div>

            <div class="latency-chart">
              <h4>延迟趋势</h4>
              <div class="latency-bars">
                <div
                  v-for="(val, idx) in latencyHistory.slice(-20)"
                  :key="idx"
                  class="latency-bar"
                  :style="{
                    height: Math.min(val / 5, 100) + 'px',
                    background: val < 300 ? '#67c23a' : '#e6a23c',
                  }"
                  :title="val.toFixed(1) + 'ms'"
                />
              </div>
              <div class="latency-range">
                <span>0ms</span>
                <span>300ms (目标)</span>
                <span>500ms</span>
              </div>
            </div>
          </div>
        </el-card>
      </el-col>
    </el-row>
  </div>
</template>

<script setup>
import { ref, computed, onBeforeUnmount } from 'vue'
import { ElMessage } from 'element-plus'

const videoElement = ref(null)
const canvasElement = ref(null)
const cameraActive = ref(false)
const latestResult = ref(null)
const latency = ref(0)
const fps = ref(0)
const avgConf = ref(0)
const currentDetections = ref(0)
const totalFrames = ref(0)
const latencyHistory = ref([])

let stream = null
let ws = null
let frameTimer = null
let reconnectTimer = null
let lastFrameTime = 0

const avgLatency = computed(() => {
  if (latencyHistory.value.length === 0) return 0
  const sum = latencyHistory.value.reduce((a, b) => a + b, 0)
  return Math.round(sum / latencyHistory.value.length)
})

const startCamera = async () => {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 1280, height: 720, facingMode: 'environment' },
    })
    if (videoElement.value) {
      videoElement.value.srcObject = stream
    }
    cameraActive.value = true
    latencyHistory.value = []
    totalFrames.value = 0

    connectWebSocket()
    startFrameCapture()

    ElMessage.success('摄像头已开启')
  } catch (err) {
    ElMessage.error('无法访问摄像头: ' + err.message)
  }
}

const stopCamera = () => {
  if (reconnectTimer) {
    clearTimeout(reconnectTimer)
    reconnectTimer = null
  }
  if (stream) {
    stream.getTracks().forEach(track => track.stop())
    stream = null
  }
  if (ws) {
    ws.close()
    ws = null
  }
  if (frameTimer) {
    clearInterval(frameTimer)
    frameTimer = null
  }
  cameraActive.value = false
  ElMessage.info('摄像头已关闭')
}

onBeforeUnmount(() => {
  if (cameraActive.value) stopCamera()
})

const connectWebSocket = () => {
  const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  ws = new WebSocket(`${wsProtocol}//${window.location.host}/ws/camera`)

  ws.onopen = () => {
    console.log('WebSocket connected')
  }

  ws.onmessage = (event) => {
    if (typeof event.data === 'string') {
      try {
        const result = JSON.parse(event.data)
        if (result.error) {
          console.error('Detection error:', result.error)
          return
        }
        latestResult.value = result
        currentDetections.value = result.total_count
        totalFrames.value++
        latency.value = result.inference_time_ms
        avgConf.value = result.avg_confidence ?? 0
        fps.value = result.fps ?? 0
        latencyHistory.value.push(result.inference_time_ms)
        if (latencyHistory.value.length > 100) {
          latencyHistory.value.shift()
        }
      } catch (e) {
        console.error('Failed to parse WebSocket message:', e)
      }
    } else if (event.data instanceof Blob) {
      // Draw annotated frame on canvas
      const canvas = canvasElement.value
      if (canvas) {
        const ctx = canvas.getContext('2d')
        const img = new Image()
        img.onload = () => {
          canvas.width = img.width
          canvas.height = img.height
          ctx.drawImage(img, 0, 0)
          URL.revokeObjectURL(img.src)
        }
        img.src = URL.createObjectURL(event.data)
      }
    }
  }

  ws.onerror = (err) => {
    console.error('WebSocket error:', err)
  }

  ws.onclose = () => {
    if (cameraActive.value) {
      reconnectTimer = setTimeout(() => {
        reconnectTimer = null
        if (cameraActive.value) connectWebSocket()
      }, 3000)
    }
  }
}

const startFrameCapture = () => {
  const video = videoElement.value
  const canvas = canvasElement.value
  if (!video || !canvas) return

  const captureCanvas = document.createElement('canvas')
  const captureCtx = captureCanvas.getContext('2d')

  frameTimer = setInterval(() => {
    if (!ws || ws.readyState !== WebSocket.OPEN) return
    if (video.videoWidth === 0) return

    captureCanvas.width = video.videoWidth
    captureCanvas.height = video.videoHeight
    captureCtx.drawImage(video, 0, 0)

    captureCanvas.toBlob((blob) => {
      if (blob && ws && ws.readyState === WebSocket.OPEN) {
        ws.send(blob)
      }
    }, 'image/jpeg', 0.7)
  }, 100)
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

.camera-area {
  min-height: 450px;
  display: flex;
  align-items: center;
  justify-content: center;
  background: #000;
  border-radius: 8px;
  overflow: hidden;
}

.camera-placeholder {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 60px;
  color: #909399;
}

.hint {
  font-size: 12px;
  color: #606266;
  margin-top: 8px;
}

.camera-feed {
  position: relative;
  width: 100%;
}

.camera-video {
  width: 100%;
  max-height: 500px;
}

.detection-canvas {
  position: absolute;
  top: 0;
  left: 0;
  width: 100%;
  height: 100%;
  pointer-events: none;
}

.latency-badge {
  position: absolute;
  top: 10px;
  right: 10px;
  display: flex;
  gap: 8px;
}

.camera-info {
  margin-top: 16px;
  padding: 12px;
  background: #f5f7fa;
  border-radius: 8px;
}

.info-item {
  text-align: center;
}

.info-label {
  display: block;
  font-size: 12px;
  color: #909399;
  margin-bottom: 4px;
}

.info-value {
  font-size: 20px;
  font-weight: 600;
  color: #303133;
}

.result-card {
  height: 100%;
}

.count-section {
  margin-top: 16px;
}

.count-section h4, .detection-list h4, .latency-chart h4 {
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

.detection-list {
  margin-top: 16px;
}

.latency-chart {
  margin-top: 16px;
}

.latency-bars {
  display: flex;
  align-items: flex-end;
  gap: 3px;
  height: 100px;
  padding: 0 4px;
  border-bottom: 1px solid #dcdfe6;
}

.latency-bar {
  flex: 1;
  min-width: 6px;
  border-radius: 2px 2px 0 0;
  transition: height 0.3s ease;
}

.latency-range {
  display: flex;
  justify-content: space-between;
  font-size: 10px;
  color: #909399;
  margin-top: 4px;
}
</style>
