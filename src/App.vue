<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import VrmViewport from './VrmViewport.vue'
import { PreviewSource } from './preview'
import { isHosted, onFrame, vtSetRig, vtStart, vtStatus, vtStop } from './host'
import { describeStatus, errorText, type TrackerView } from './status'
import type { Background, RigPayload } from './types'

const BACKGROUNDS: { id: Background; label: string }[] = [
  { id: 'black', label: 'Black' },
  { id: 'white', label: 'White' },
  { id: 'chroma', label: 'Chroma' },
]

const hosted = isHosted()
const viewport = ref<InstanceType<typeof VrmViewport> | null>(null)

const background = ref<Background>('black')
const tracker = ref<TrackerView | null>(null)
const cameras = computed(() => tracker.value?.cameras ?? [])
const cameraIndex = ref(0)
const busy = ref(false)
const error = ref('')
const modelName = ref('')
const dragging = ref(false)
const fps = ref(0)
const frameId = ref(0)
const rigReady = ref(false)

let unlisten: (() => void) | null = null
let previewTimer = 0

const running = computed(() => tracker.value?.running ?? false)
const canStart = computed(() => hosted && rigReady.value && !running.value && !busy.value)

function refresh(status: Awaited<ReturnType<typeof vtStatus>>) {
  tracker.value = describeStatus(status, hosted)
}

async function init() {
  if (hosted) {
    try {
      refresh(await vtStatus())
      unlisten = await onFrame((frame) => {
        frameId.value = frame.frameId
        viewport.value?.applyFrame(frame)
      })
    } catch (err) {
      error.value = errorText(err)
    }
  }
  await loadModel('/models/sample.vrm', 'sample.vrm')
}

async function loadModel(url: string, name: string) {
  error.value = ''
  stopPreview()
  rigReady.value = false
  try {
    const rig = await viewport.value?.load(url)
    if (!rig) {
      return
    }
    modelName.value = name
    rigReady.value = true
    if (hosted) {
      // The solver needs the rest skeleton before it can retarget anything.
      await vtSetRig(rig)
      // Contract asks for an auto-start attempt after registration; a tracker
      // that cannot open a camera just leaves the error in the sidebar.
      if (!running.value) {
        await start()
      }
    } else {
      startPreview(rig)
    }
  } catch (err) {
    error.value = errorText(err)
  }
}

function startPreview(rig: RigPayload) {
  stopPreview()
  const source = new PreviewSource(rig)
  previewTimer = window.setInterval(() => {
    const frame = source.next()
    frameId.value = frame.frameId
    viewport.value?.applyFrame(frame)
  }, 33)
}

function stopPreview() {
  if (previewTimer) {
    clearInterval(previewTimer)
    previewTimer = 0
  }
}

async function start() {
  if (!hosted) {
    return
  }
  busy.value = true
  error.value = ''
  try {
    refresh(await vtStart(cameraIndex.value, 1280, 720, 60))
  } catch (err) {
    error.value = errorText(err)
    refresh(await vtStatus())
  } finally {
    busy.value = false
  }
}

async function stop() {
  if (!hosted) {
    return
  }
  busy.value = true
  try {
    refresh(await vtStop())
  } catch (err) {
    error.value = errorText(err)
  } finally {
    busy.value = false
  }
}

function onDrop(event: DragEvent) {
  dragging.value = false
  const file = event.dataTransfer?.files?.[0]
  if (!file) {
    return
  }
  if (!file.name.toLowerCase().endsWith('.vrm')) {
    error.value = 'drop a .vrm file'
    return
  }
  const url = URL.createObjectURL(file)
  void loadModel(url, file.name).finally(() => URL.revokeObjectURL(url))
}

watch(background, (value) => viewport.value?.setBackground(value))

onMounted(init)
onBeforeUnmount(() => {
  unlisten?.()
  stopPreview()
})
</script>

<template>
  <div class="app">
    <aside class="sidebar">
      <div class="brand">
        <h1>VTuber Engine</h1>
        <span class="ver">v0.1.0</span>
      </div>

      <section class="group">
        <h2>Avatar</h2>
        <div
          class="drop"
          :class="{ over: dragging }"
          @dragover.prevent="dragging = true"
          @dragleave.prevent="dragging = false"
          @drop.prevent="onDrop"
        >
          <template v-if="modelName">
            <strong>{{ modelName }}</strong><br />
            drop another .vrm to swap
          </template>
          <template v-else>drop a .vrm file here</template>
        </div>
        <div class="row">
          <button :disabled="!modelName" @click="viewport?.resetView()">Reset view</button>
        </div>
      </section>

      <section class="group">
        <h2>Background</h2>
        <div class="segmented">
          <button
            v-for="option in BACKGROUNDS"
            :key="option.id"
            :class="{ active: background === option.id }"
            @click="background = option.id"
          >
            {{ option.label }}
          </button>
        </div>
      </section>

      <section class="group">
        <h2>Tracker</h2>
        <select v-model.number="cameraIndex" :disabled="!hosted || running || !cameras.length">
          <option v-if="!cameras.length" :value="0">no cameras detected</option>
          <option v-for="cam in cameras" :key="cam.index" :value="cam.index">
            {{ cam.index }} — {{ cam.name }}
          </option>
        </select>
        <div class="row">
          <button class="primary" :disabled="!canStart" @click="start">
            {{ running ? 'Running' : 'Start' }}
          </button>
          <button class="danger" :disabled="!hosted || !running || busy" @click="stop">Stop</button>
        </div>
        <div v-if="!hosted" class="note">
          browser preview (no host) — the procedural source drives the avatar so the renderer can
          be checked without the native tracker
        </div>
        <div v-else-if="!rigReady" class="note">waiting for the avatar rig…</div>
      </section>

      <section v-if="tracker" class="group">
        <h2>Status</h2>
        <div class="stat">
          <span class="k">state</span>
          <span class="v">
            <span class="dot" :class="running ? 'ok' : 'warn'" />
            {{ running ? 'running' : 'idle' }}
          </span>
        </div>
        <div class="stat">
          <span class="k">backend</span>
          <span class="v">{{ tracker.backend }}</span>
        </div>
        <div class="stat">
          <span class="k">abi</span>
          <span class="v">
            <span class="dot" :class="tracker.abiOk ? 'ok' : 'bad'" />
            v{{ tracker.abiVersion }}{{ tracker.abiOk ? '' : ' mismatch' }}
          </span>
        </div>
        <div class="stat">
          <span class="k">solver</span>
          <span class="v">{{ rigReady ? 'rig registered' : 'no rig' }}</span>
        </div>
        <div v-if="tracker.lastError" class="error">{{ tracker.lastError }}</div>
      </section>

      <div v-if="error" class="error">{{ error }}</div>
    </aside>

    <VrmViewport ref="viewport" @stats="fps = $event.fps">
      <div class="hud">
        <span><b>{{ fps.toFixed(0) }}</b> fps</span>
        <span>frame <b>{{ frameId }}</b></span>
        <span v-if="!hosted" class="badge">preview</span>
      </div>
      <div v-if="!modelName" class="center">
        <div>
          <strong>No avatar loaded</strong><br />
          drop a .vrm file into the sidebar
        </div>
      </div>
    </VrmViewport>
  </div>
</template>
