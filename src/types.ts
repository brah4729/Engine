/** Wire types shared with the Rust host (see docs/CONTRACT.md). */

export interface CameraEntry {
  index: number
  name: string
  backend: string
}

export interface VtStatus {
  abiVersion: number
  abiOk: boolean
  backend: string
  running: boolean
  cameras: CameraEntry[]
  lastError: string
}

export interface RigPayload {
  /** Rest local y of the normalized `hips` node. */
  hipsHeight: number
  /** Rest local positions of the normalized humanoid bones. */
  bones: Record<string, [number, number, number]>
}

export interface VtFrame {
  frameId: number
  timestampMs: number
  /** Local position for the normalized `hips` node. */
  hips: [number, number, number]
  /** Local (parent-relative) quaternions keyed by VRM humanoid bone name. */
  bones: Record<string, [number, number, number, number]>
  /** VRM expression preset name -> weight. */
  expressions: Record<string, number>
}

export type Background = 'black' | 'white' | 'chroma'
