import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import {
  VRM,
  VRMHumanBoneList,
  VRMHumanBoneName,
  VRMLoaderPlugin,
  VRMUtils,
} from '@pixiv/three-vrm'
import type { Background, RigPayload, VtFrame } from './types'

/** Chroma key green: the broadcast-standard #00b140, not a garish pure green. */
const BACKGROUNDS: Record<Background, number> = {
  black: 0x000000,
  white: 0xffffff,
  chroma: 0x00b140,
}

/** How fast the rendered bones catch up to the last solved frame (1/s). */
const CATCH_UP = 22

export interface StageStats {
  fps: number
  frameId: number
}

export class AvatarStage {
  readonly scene = new THREE.Scene()
  readonly camera: THREE.PerspectiveCamera
  private readonly renderer: THREE.WebGLRenderer
  private readonly controls: OrbitControls
  private readonly clock = new THREE.Clock()

  private vrm: VRM | null = null
  private raf = 0
  private disposed = false

  /** Quaternions from the latest solved frame, still being caught up to. */
  private readonly boneTargets = new Map<string, THREE.Quaternion>()
  private readonly hipsTarget = new THREE.Vector3()
  private hipsReady = false

  private frames = 0
  private fpsWindowStart = 0
  private lastFrameId = 0

  onStats: ((stats: StageStats) => void) | null = null

  constructor(private readonly canvas: HTMLCanvasElement) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true })
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    this.renderer.outputColorSpace = THREE.SRGBColorSpace
    // MToon is authored for unlit-ish output; any tone mapping washes it out.
    this.renderer.toneMapping = THREE.NoToneMapping

    this.camera = new THREE.PerspectiveCamera(35, 1, 0.05, 50)
    this.camera.position.set(0, 1.35, 2.6)

    this.controls = new OrbitControls(this.camera, canvas)
    this.controls.enableDamping = true
    this.controls.dampingFactor = 0.08
    this.controls.minDistance = 0.6
    this.controls.maxDistance = 8
    this.controls.maxPolarAngle = Math.PI * 0.95

    this.setBackground('black')

    const hemi = new THREE.HemisphereLight(0xffffff, 0x30343c, 1.6)
    const key = new THREE.DirectionalLight(0xffffff, 2.2)
    key.position.set(1.2, 2.4, 2.0)
    const fill = new THREE.DirectionalLight(0xbcd0ff, 0.8)
    fill.position.set(-1.6, 1.2, -1.4)
    this.scene.add(hemi, key, fill)

    this.resize()
    this.clock.start()
    this.fpsWindowStart = performance.now()
    this.tick()
  }

  setBackground(background: Background) {
    this.scene.background = new THREE.Color(BACKGROUNDS[background])
  }

  /** Loads a VRM and returns the rest skeleton the solver needs. */
  async loadVRM(url: string): Promise<RigPayload> {
    const loader = new GLTFLoader()
    loader.register((parser) => new VRMLoaderPlugin(parser))
    const gltf = await loader.loadAsync(url)
    const vrm = gltf.userData.vrm as VRM | undefined
    if (!vrm) {
      throw new Error('that file is not a VRM (no VRM extension found)')
    }

    // VRM 0.x is authored facing -Z; rotate it to the 1.0 convention.
    VRMUtils.rotateVRM0(vrm)

    if (this.vrm) {
      this.scene.remove(this.vrm.scene)
      VRMUtils.deepDispose(this.vrm.scene)
    }
    this.vrm = vrm
    this.scene.add(vrm.scene)

    // Rest positions are only meaningful once the hierarchy is up to date.
    vrm.scene.updateMatrixWorld(true)
    vrm.update(0)

    this.frameCamera(vrm)
    this.boneTargets.clear()
    this.hipsReady = false
    return readRig(vrm)
  }

  /** Called by the host bridge (or the preview generator) once per frame. */
  applyFrame(frame: VtFrame) {
    const vrm = this.vrm
    if (!vrm || frame.frameId === this.lastFrameId) {
      return
    }
    this.lastFrameId = frame.frameId

    this.boneTargets.clear()
    for (const [name, q] of Object.entries(frame.bones)) {
      this.boneTargets.set(name, new THREE.Quaternion(q[0], q[1], q[2], q[3]))
    }

    if (!this.hipsReady) {
      this.hipsTarget.set(frame.hips[0], frame.hips[1], frame.hips[2])
      this.hipsReady = true
    } else {
      this.hipsTarget.set(frame.hips[0], frame.hips[1], frame.hips[2])
    }

    const expressions = vrm.expressionManager
    if (expressions) {
      expressions.resetValues()
      for (const [name, weight] of Object.entries(frame.expressions)) {
        expressions.setValue(name, weight)
      }
    }
  }

  resetView() {
    if (this.vrm) {
      this.frameCamera(this.vrm)
    }
  }

  dispose() {
    this.disposed = true
    cancelAnimationFrame(this.raf)
    this.controls.dispose()
    if (this.vrm) {
      VRMUtils.deepDispose(this.vrm.scene)
      this.vrm = null
    }
    this.renderer.dispose()
  }

  private frameCamera(vrm: VRM) {
    const box = new THREE.Box3().setFromObject(vrm.scene)
    if (box.isEmpty()) {
      return
    }
    const size = box.getSize(new THREE.Vector3())
    const center = box.getCenter(new THREE.Vector3())
    const height = Math.max(size.y, 1)
    this.camera.position.set(center.x, center.y + height * 0.06, center.z + height * 1.55)
    this.camera.near = Math.max(height / 200, 0.02)
    this.camera.far = height * 20
    this.camera.updateProjectionMatrix()
    this.controls.target.copy(center)
    this.controls.update()
  }

  private tick = () => {
    if (this.disposed) {
      return
    }
    this.raf = requestAnimationFrame(this.tick)

    const dt = Math.min(this.clock.getDelta(), 0.1)
    this.controls.update()

    const vrm = this.vrm
    if (vrm) {
      // Rotations are already smoothed by the 1€ filter in Rust, so they are
      // applied as-is. The hips position gets a short lerp because it arrives
      // at up to 30 Hz while we render at display rate.
      const blend = 1 - Math.exp(-CATCH_UP * dt)
      for (const [name, target] of this.boneTargets) {
        const node = vrm.humanoid.getNormalizedBoneNode(name as VRMHumanBoneName)
        if (!node) {
          continue
        }
        node.quaternion.copy(target)
      }
      const hips = vrm.humanoid.getNormalizedBoneNode('hips')
      if (hips && this.hipsReady) {
        hips.position.lerp(this.hipsTarget, blend)
      }
      vrm.update(dt)
    }

    this.renderer.render(this.scene, this.camera)

    this.frames += 1
    const now = performance.now()
    if (now - this.fpsWindowStart >= 500) {
      const fps = (this.frames * 1000) / (now - this.fpsWindowStart)
      this.onStats?.({ fps, frameId: this.lastFrameId })
      this.frames = 0
      this.fpsWindowStart = now
    }
  }

  private resize() {
    const width = this.canvas.clientWidth || 1
    const height = this.canvas.clientHeight || 1
    this.renderer.setSize(width, height, false)
    this.camera.aspect = width / height
    this.camera.updateProjectionMatrix()
  }

  /** Watches the canvas box; the sidebar can be resized or the window moved. */
  observeSize() {
    const observer = new ResizeObserver(() => this.resize())
    observer.observe(this.canvas)
    return observer
  }
}

/**
 * Rest skeleton in the normalized (identity-rotation) rig, which is what the
 * solver's maths assumes. Missing bones are simply omitted.
 */
function readRig(vrm: VRM): RigPayload {
  const bones: Record<string, [number, number, number]> = {}
  for (const name of VRMHumanBoneList) {
    const node = vrm.humanoid.getNormalizedBoneNode(name)
    if (!node) {
      continue
    }
    bones[name] = [node.position.x, node.position.y, node.position.z]
  }
  const hips = vrm.humanoid.getNormalizedBoneNode('hips')
  return {
    hipsHeight: hips ? hips.position.y : 0.9,
    bones,
  }
}
