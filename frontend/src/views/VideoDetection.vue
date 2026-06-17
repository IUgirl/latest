<template>
  <div class="video-detection">
    <el-row :gutter="20">
      <el-col :span="16">
        <el-card shadow="hover">
          <template #header>
            <div class="card-header">
              <span class="card-title">视频食材检测</span>
              <el-upload
                ref="uploadRef"
                :auto-upload="false"
                :show-file-list="false"
                accept="video/*"
                :on-change="handleFileChange"
              >
                <el-button type="primary">
                  <el-icon><Upload /></el-icon>
                  选择视频
                </el-button>
              </el-upload>
            </div>
          </template>

          <div class="video-area">
            <div v-if="!videoUrl" class="upload-placeholder" @click="triggerUpload">
              <el-icon size="48" color="#c0c4cc"><VideoCamera /></el-icon>
              <p>点击选择视频文件</p>
              <p class="hint">支持 MP4、AVI、MOV 等格式</p>
            </div>
            <div v-else class="video-wrapper">
              <video
                ref="videoPlayer"
                :src="videoUrl"
                controls
                class="video-player"
                @loadedmetadata="onVideoLoaded"
              />
              <canvas ref="overlayCanvas" class="overlay-canvas" />
            </div>
          </div>

          <div v-if="videoUrl" class="controls">
            <el-button v-if="!isProcessing" type="primary" @click="startDetection">
              <el-icon><CaretRight /></el-icon>
              开始检测
            </el-button>
            <el-button v-else type="danger" @click="stopDetection">
              <el-icon><VideoPause /></el-icon>
              停止检测
            </el-button>
            <el-button @click="resetVideo">
              <el-icon><RefreshRight /></el-icon>
              重新选择
            </el-button>
            <div class="fps-display">
              <el-tag type="info">FPS: {{ currentFps }}</el-tag>
              <el-tag type="success">帧: {{ currentFrame }}</el-tag>
              <el-tag type="warning">检测: {{ currentCount }}</el-tag>
              <el-tag :type="currentConf >= 0.7 ? 'success' : 'danger'">置信度: {{ (currentConf * 100).toFixed(0) }}%</el-tag>
            </div>
          </div>
        </el-card>
      </el-col>

      <el-col :span="8">
        <el-card shadow="hover" class="result-card">
          <template #header>
            <span class="card-title">实时统计</span>
          </template>

          <div v-if="!isProcessing && frameResults.length === 0">
            <el-empty description="开始检测后显示统计数据" />
          </div>

          <div v-else>
            <el-descriptions :column="1" border size="small">
              <el-descriptions-item label="处理帧数">
                {{ frameResults.length }}
              </el-descriptions-item>
              <el-descriptions-item label="平均检测时间">
                {{ avgDetectionTime.toFixed(1) }}ms
              </el-descriptions-item>
              <el-descriptions-item label="累计检测食材">
                <el-tag type="primary">{{ totalDetections }}</el-tag>
              </el-descriptions-item>
            </el-descriptions>

            <div class="count-section">
              <h4>累计食材统计</h4>
              <div class="count-grid">
                <div
                  v-for="(count, name) in accumulatedCounts"
                  :key="name"
                  class="count-item"
                >
                  <el-badge :value="count" type="primary">
                    <el-tag>{{ name }}</el-tag>
                  </el-badge>
                </div>
              </div>
            </div>

            <div class="history-section">
              <h4>最近检测帧</h4>
              <div class="frame-list">
                <div
                  v-for="(frame, idx) in recentFrames"
                  :key="idx"
                  class="frame-item"
                >
                  <span class="frame-num">帧 #{{ frame.frame_number }}</span>
                  <span class="frame-count">{{ frame.detections.length }} 个食材</span>
                  <span class="frame-time">{{ frame.inference_time_ms.toFixed(1) }}ms</span>
                </div>
              </div>
            </div>
          </div>
        </el-card>
      </el-col>
    </el-row>
  </div>
</template>

<script setup>
import { ref, computed } from 'vue'
import { ElMessage } from 'element-plus'

const uploadRef = ref(null)
const videoPlayer = ref(null)
const overlayCanvas = ref(null)
const videoUrl = ref('')
const isProcessing = ref(false)
const currentFps = ref(0)
const currentFrame = ref(0)
const currentCount = ref(0)
const currentConf = ref(0)
const frameResults = ref([])
const accumulatedCounts = ref({})
const totalDetections = ref(0)

const avgDetectionTime = computed(() => {
  if (frameResults.value.length === 0) return 0
  const total = frameResults.value.reduce((sum, f) => sum + f.inference_time_ms, 0)
  return total / frameResults.value.length
})

const recentFrames = computed(() => {
  return frameResults.value.slice(-10).reverse()
})

let ws = null
let processingTimer = null
let canvasCtx = null
let tempCanvas = null
let tempCtx = null

const triggerUpload = () => {
  uploadRef.value?.$el?.querySelector('input')?.click()
}

const handleFileChange = (file) => {
  videoUrl.value = URL.createObjectURL(file.raw)
  frameResults.value = []
  accumulatedCounts.value = {}
  totalDetections.value = 0
}

const onVideoLoaded = () => {
  const video = videoPlayer.value
  const canvas = overlayCanvas.value
  if (video && canvas) {
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
    canvasCtx = canvas.getContext('2d')
  }
}

const startDetection = async () => {
  isProcessing.value = true
  frameResults.value = []
  accumulatedCounts.value = {}
  totalDetections.value = 0

  const video = videoPlayer.value
  if (!video) return

  video.currentTime = 0
  video.play()

  const captureInterval = 1000 / 15
  let lastCapture = 0

  const processFrame = async () => {
    if (!isProcessing.value || video.paused || video.ended) return

    const now = performance.now()
    if (now - lastCapture < captureInterval) {
      requestAnimationFrame(processFrame)
      return
    }
    lastCapture = now

    try {
      if (!tempCanvas) {
        tempCanvas = document.createElement('canvas')
        tempCtx = tempCanvas.getContext('2d')
      }
      tempCanvas.width = video.videoWidth
      tempCanvas.height = video.videoHeight
      tempCtx.drawImage(video, 0, 0)

      const blob = await new Promise(resolve => tempCanvas.toBlob(resolve, 'image/jpeg', 0.8))
      if (!blob) return

      const formData = new FormData()
      formData.append('file', blob, 'frame.jpg')

      const response = await fetch('/api/detect/image', {
        method: 'POST',
        body: formData,
      })
      if (!response.ok) throw new Error(`HTTP ${response.status}`)
      const result = await response.json()

      currentFrame.value++
      currentCount.value = result.total_count
      currentConf.value = result.avg_confidence ?? 0
      frameResults.value.push({
        frame_number: currentFrame.value,
        detections: result.detections,
        inference_time_ms: result.inference_time_ms,
      })
      // Cap frame results to prevent unbounded memory growth
      if (frameResults.value.length > 1000) {
        frameResults.value.splice(0, frameResults.value.length - 1000)
      }

      for (const [name, count] of Object.entries(result.count_by_class)) {
        accumulatedCounts.value[name] = (accumulatedCounts.value[name] || 0) + count
        totalDetections.value += count
      }

      if (frameResults.value.length > 1) {
        const elapsed = (performance.now() - now) / 1000
        currentFps.value = elapsed > 0 ? Math.round(1 / elapsed) : 0
      }
    } catch (err) {
      console.error('Frame processing error:', err)
    }

    if (isProcessing.value) {
      requestAnimationFrame(processFrame)
    }
  }

  requestAnimationFrame(processFrame)
}

const stopDetection = () => {
  isProcessing.value = false
  if (videoPlayer.value) {
    videoPlayer.value.pause()
  }
}

const resetVideo = () => {
  stopDetection()
  videoUrl.value = ''
  frameResults.value = []
  accumulatedCounts.value = {}
  totalDetections.value = 0
  currentFrame.value = 0
  currentFps.value = 0
  currentCount.value = 0
  currentConf.value = 0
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

.video-area {
  min-height: 400px;
  display: flex;
  align-items: center;
  justify-content: center;
  background: #000;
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

.hint {
  font-size: 12px;
  color: #606266;
  margin-top: 8px;
}

.video-wrapper {
  position: relative;
  width: 100%;
}

.video-player {
  width: 100%;
  max-height: 500px;
}

.overlay-canvas {
  position: absolute;
  top: 0;
  left: 0;
  width: 100%;
  height: 100%;
  pointer-events: none;
}

.controls {
  display: flex;
  align-items: center;
  gap: 12px;
  margin-top: 16px;
  flex-wrap: wrap;
}

.fps-display {
  display: flex;
  gap: 8px;
  margin-left: auto;
}

.result-card {
  height: 100%;
}

.count-section {
  margin-top: 16px;
}

.count-section h4, .history-section h4 {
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

.history-section {
  margin-top: 16px;
}

.frame-list {
  max-height: 300px;
  overflow-y: auto;
}

.frame-item {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 8px 12px;
  border-bottom: 1px solid #ebeef5;
  font-size: 13px;
}

.frame-num {
  color: #409eff;
  font-weight: 500;
}

.frame-count {
  color: #303133;
}

.frame-time {
  color: #909399;
}
</style>
