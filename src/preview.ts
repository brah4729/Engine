import { Euler, Quaternion } from 'three'
import type { RigPayload, VtFrame } from './types'

/**
 * Procedural stand-in for the native host, used when the page is opened in a
 * plain browser (`bun run dev` without Tauri). Emits the same `VtFrame` shape
 * at the same 30 Hz so the renderer can be developed and verified anywhere.
 */
export class PreviewSource {
  private readonly start = performance.now()
  private frameId = 0
  private readonly q = new Quaternion()
  private readonly e = new Euler()

  constructor(private rig: RigPayload) {}

  next(): VtFrame {
    const t = (performance.now() - this.start) / 1000
    const bones: Record<string, [number, number, number, number]> = {}
    const names = Object.keys(this.rig.bones)

    for (const name of names) {
      bones[name] = [0, 0, 0, 1]
    }

    const set = (name: string, x: number, y: number, z: number) => {
      if (!(name in bones)) {
        return
      }
      this.e.set(x, y, z, 'XYZ')
      this.q.setFromEuler(this.e)
      bones[name] = [this.q.x, this.q.y, this.q.z, this.q.w]
    }

    const wave = Math.sin(t * 2.4)

    // Torso: gentle sway and a slow turn, so the whole chain is exercised.
    set('hips', 0, Math.sin(t * 0.55) * 0.12, Math.sin(t * 0.9) * 0.03)
    set('spine', 0, Math.sin(t * 0.55 + 0.2) * 0.05, Math.sin(t * 0.9 + 0.3) * 0.03)
    set('chest', 0, Math.sin(t * 0.55 + 0.4) * 0.04, 0)
    set('neck', 0, Math.sin(t * 0.7 + 0.9) * 0.05, 0)
    set('head', Math.sin(t * 1.1) * 0.06, Math.sin(t * 0.7) * 0.22, Math.sin(t * 0.9) * 0.05)

    // Left arm up and waving, right arm relaxed at the side.
    set('leftShoulder', 0, 0, 0.12)
    set('leftUpperArm', 0, 0, 1.1 + wave * 0.32)
    set('leftLowerArm', 0, 0.15 * wave, 0.3 + wave * 0.45)
    set('leftHand', 0, 0, wave * 0.25)

    set('rightShoulder', 0, 0, -0.1)
    set('rightUpperArm', 0, 0, 1.12)
    set('rightLowerArm', 0, 0, 0.18)
    set('rightHand', 0, 0, -0.05)

    // A loose curl through the fingers of both hands.
    for (const side of ['left', 'right']) {
      const dir = side === 'left' ? 1 : -1
      const curl = 0.18 + 0.1 * Math.sin(t * 1.3)
      for (const finger of ['Index', 'Middle', 'Ring', 'Little']) {
        set(`${side}${finger}Proximal`, 0, dir * curl * 0.6, 0)
        set(`${side}${finger}Intermediate`, 0, dir * curl, 0)
        set(`${side}${finger}Distal`, 0, dir * curl, 0)
      }
      set(`${side}ThumbProximal`, 0, dir * 0.2, 0)
      set(`${side}ThumbDistal`, 0, dir * 0.2, 0)
    }

    const expressions: Record<string, number> = {}
    // Sharp, sparse blinks: a high power of a slow sine is mostly zero.
    const blink = Math.pow(Math.max(0, Math.sin(t * 1.9)), 16)
    const jaw = 0.22 + 0.22 * Math.sin(t * 3.1)
    const happy = 0.55 + 0.35 * Math.sin(t * 0.7)
    if (blink > 0.01) expressions.blink = blink
    if (jaw > 0.01) expressions.aa = jaw
    if (happy > 0.01) expressions.happy = happy

    this.frameId += 1
    return {
      frameId: this.frameId,
      timestampMs: t * 1000,
      hips: [0, this.rig.hipsHeight + Math.sin(t * 1.6) * 0.012, 0],
      bones,
      expressions,
    }
  }
}
