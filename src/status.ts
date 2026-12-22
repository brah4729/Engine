import type { CameraEntry, VtStatus } from './types'

/** Everything the HUD shows about the tracker. */
export interface TrackerView {
  abiVersion: string
  abiOk: boolean
  backend: string
  running: boolean
  cameras: CameraEntry[]
  lastError: string
  hosted: boolean
}

export function describeStatus(status: VtStatus, hosted: boolean): TrackerView {
  return {
    abiVersion: `${status.abiVersion}`,
    abiOk: status.abiOk,
    backend: status.backend || 'unknown',
    running: status.running,
    cameras: status.cameras,
    lastError: status.lastError,
    hosted,
  }
}

export function errorText(err: unknown): string {
  if (typeof err === 'string') {
    return err
  }
  if (err instanceof Error) {
    return err.message
  }
  return String(err)
}
