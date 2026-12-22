import { invoke } from '@tauri-apps/api/core'
import { listen, type UnlistenFn } from '@tauri-apps/api/event'
import type { RigPayload, VtFrame, VtStatus } from './types'

/** True when the page is inside the Tauri host rather than a plain browser. */
export const isHosted = (): boolean =>
  typeof window !== 'undefined' && '__TAURI_INTERNALS__' in window

export async function vtStatus(): Promise<VtStatus> {
  return invoke<VtStatus>('vt_status')
}

export async function vtStart(
  cameraIndex = 0,
  width = 1280,
  height = 720,
  fps = 60,
): Promise<VtStatus> {
  return invoke<VtStatus>('vt_start', { cameraIndex, width, height, fps })
}

export async function vtStop(): Promise<VtStatus> {
  return invoke<VtStatus>('vt_stop')
}

export async function vtSetRig(rig: RigPayload): Promise<void> {
  await invoke('vt_set_rig', { rig })
}

export async function vtSetSeed(seed: number): Promise<void> {
  await invoke('vt_set_seed', { seed })
}

export async function onFrame(handler: (frame: VtFrame) => void): Promise<UnlistenFn> {
  return listen<VtFrame>('vt-frame', (event) => handler(event.payload))
}
