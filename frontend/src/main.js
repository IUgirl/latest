import { createApp } from 'vue'
import { createRouter, createWebHistory } from 'vue-router'
import ElementPlus from 'element-plus'
import * as ElementPlusIconsVue from '@element-plus/icons-vue'
import App from './App.vue'
import ImageDetection from './views/ImageDetection.vue'
import VideoDetection from './views/VideoDetection.vue'
import CameraDetection from './views/CameraDetection.vue'
import Dashboard from './views/Dashboard.vue'

const routes = [
  { path: '/', name: 'Dashboard', component: Dashboard },
  { path: '/image', name: 'ImageDetection', component: ImageDetection },
  { path: '/video', name: 'VideoDetection', component: VideoDetection },
  { path: '/camera', name: 'CameraDetection', component: CameraDetection },
]

const router = createRouter({
  history: createWebHistory(),
  routes,
})

const app = createApp(App)
app.use(ElementPlus)
app.use(router)

for (const [key, component] of Object.entries(ElementPlusIconsVue)) {
  app.component(key, component)
}

app.mount('#app')
