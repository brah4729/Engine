<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref, shallowRef } from 'vue'
import { AvatarStage, type StageStats } from './avatar'
import type { Background, RigPayload, VtFrame } from './types'

const canvas = ref<HTMLCanvasElement | null>(null)
const stage = shallowRef<AvatarStage | null>(null)
let observer: ResizeObserver | null = null

const emit = defineEmits<{ (e: 'stats', stats: StageStats): void }>()

onMounted(() => {
  if (!canvas.value) {
    return
  }
  const s = new AvatarStage(canvas.value)
  s.onStats = (stats) => emit('stats', stats)
  observer = s.observeSize()
  stage.value = s
})

onBeforeUnmount(() => {
  observer?.disconnect()
  observer = null
  stage.value?.dispose()
  stage.value = null
})

/** Loads a VRM and resolves with the rest skeleton, or null if the stage is gone. */
async function load(url: string): Promise<RigPayload | null> {
  return stage.value ? stage.value.loadVRM(url) : null
}

function applyFrame(frame: VtFrame) {
  stage.value?.applyFrame(frame)
}

function setBackground(background: Background) {
  stage.value?.setBackground(background)
}

function resetView() {
  stage.value?.resetView()
}

defineExpose({ load, applyFrame, setBackground, resetView })
</script>

<template>
  <div class="stage">
    <canvas ref="canvas" />
    <slot />
  </div>
</template>
